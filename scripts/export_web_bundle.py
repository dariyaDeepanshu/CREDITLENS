"""Exports everything the Vercel deployment needs, straight from a completed
pipeline run (`scripts/run_pipeline.py` must have been run first):

  web/api/model_bundle/     -- LightGBM booster + metadata + a sampled feature
                               table, for the live /api/decision serverless
                               function (numpy + lightgbm only, no sklearn)
  web/public/data/          -- generated metrics / chart data for the static
                               showcase site

The serverless function reproduces `creditlens.api.main`'s decision exactly:
booster.predict -> Platt sigmoid -> cost-optimal threshold -> top-3
pred_contrib reason codes. Verified bit-identical to the training pipeline's
`predict_proba` in scripts (category codes taken from the train split, which
is what `train_champion._prep` used).

Run: python scripts/export_web_bundle.py [--n-sample 1500]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from creditlens.api.reasons import REASON_TEMPLATES
from creditlens.data.loaders import load_raw
from creditlens.data.schema import PROTECTED_ATTRIBUTES, TARGET
from creditlens.eval.metrics import reliability_curve
from creditlens.eval.splits import temporal_split
from creditlens.features.build_features import build_features

MODEL_DIR = Path("reports/models")
TABLE_DIR = Path("reports/tables")
FIG_DIR = Path("reports/figures")
WEB = Path("web")
BUNDLE = WEB / "api" / "model_bundle"
PUBLIC_DATA = WEB / "data"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sample", type=int, default=1500)
    args = ap.parse_args()

    meta = json.loads((MODEL_DIR / "champion.json").read_text())
    if meta["champion"] != "lightgbm":
        raise SystemExit("web bundle assumes the LightGBM champion (numpy-only serving path)")
    feature_cols: list[str] = meta["feature_cols"]
    cat_cols: list[str] = meta["categorical_cols"]

    model = joblib.load(MODEL_DIR / "lightgbm.joblib")
    calibrator = joblib.load(MODEL_DIR / "calibrator.joblib")
    calib_choice = json.loads((MODEL_DIR / "calibration_choice.json").read_text())["chosen"]
    if calib_choice != "platt":
        raise SystemExit(f"web bundle assumes Platt calibration, got {calib_choice}")
    platt = {"a": float(calibrator.coef_[0][0]), "c": float(calibrator.intercept_[0])}

    threshold = json.loads((TABLE_DIR / "cost_threshold.json").read_text())
    t_star = float(threshold["empirical_optimal_threshold"])

    tables = load_raw()
    features = build_features(tables)
    splits = temporal_split(features)
    train = splits["train"].to_pandas()
    test = splits["test"].to_pandas()

    # category orderings exactly as train_champion._prep saw them (train split,
    # pandas default lexical sort) -> the serverless function encodes with these
    cat_order = {c: [str(x) for x in pd.Categorical(train[c]).categories] for c in cat_cols}

    # ---- sanity: numpy path == training predict_proba, to the bit -----------
    def encode(df: pd.DataFrame) -> np.ndarray:
        X = df[feature_cols].copy()
        for c in cat_cols:
            codes = pd.Categorical(X[c].astype(str), categories=cat_order[c]).codes.astype(float)
            codes[codes < 0] = np.nan
            X[c] = codes
        return X.to_numpy(dtype=float)

    booster = model.booster_
    raw_test = booster.predict(encode(test))
    Xref = test[feature_cols].copy()
    for c in cat_cols:
        Xref[c] = pd.Categorical(Xref[c].astype(str), categories=cat_order[c])
    ref = model.predict_proba(Xref)[:, 1]
    assert np.abs(raw_test - ref).max() < 1e-9, "numpy serving path diverges from training predict_proba"

    # ---- sampled applicant table ------------------------------------------
    n = min(args.n_sample, len(test))
    sample = test.sample(n=n, random_state=7).reset_index(drop=True)
    raw = booster.predict(encode(sample))
    calibrated = _sigmoid(platt["a"] * raw + platt["c"])
    contrib = booster.predict(encode(sample), pred_contrib=True)  # (n, n_feat + 1)

    applicants = {}
    gallery = []
    for i, sk in enumerate(sample["SK_ID_CURR"].tolist()):
        feats_raw = {}
        for c in feature_cols:
            v = sample.iloc[i][c]
            if c in cat_cols:
                feats_raw[c] = None if pd.isna(v) else str(v)
            else:
                feats_raw[c] = None if pd.isna(v) else float(v)
        applicants[str(int(sk))] = {
            "features": feats_raw,
            "protected": {k: (None if pd.isna(sample.iloc[i][k]) else str(sample.iloc[i][k]))
                          for k in PROTECTED_ATTRIBUTES},
            "actual_outcome": int(sample.iloc[i][TARGET]),
        }
        order = np.argsort(-contrib[i][:-1])
        top3 = [
            {"feature": feature_cols[j],
             "contribution": float(contrib[i][j]),
             "reason": REASON_TEMPLATES.get(feature_cols[j],
                                            "Model factor: " + feature_cols[j].replace("_", " ").capitalize())}
            for j in order[:3] if contrib[i][j] > 0
        ]
        gallery.append({
            "sk_id_curr": int(sk),
            "calibrated_pd": round(float(calibrated[i]), 4),
            "decision": "reject" if calibrated[i] >= t_star else "approve",
            "actual_outcome": int(sample.iloc[i][TARGET]),
            "protected": {k: (None if pd.isna(sample.iloc[i][k]) else str(sample.iloc[i][k]))
                          for k in PROTECTED_ATTRIBUTES},
            "reason_codes": [{"feature": r["feature"], "shap_contribution": round(r["contribution"], 4),
                              "reason": r["reason"]} for r in top3],
        })

    BUNDLE.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(BUNDLE / "booster.txt"))
    (BUNDLE / "meta.json").write_text(json.dumps({
        "feature_cols": feature_cols,
        "categorical_cols": cat_cols,
        "cat_order": cat_order,
        "platt": platt,
        "threshold": t_star,
        "analytic_threshold": float(threshold["analytic_optimal_threshold"]),
        "net_margin_rate": threshold["net_margin_rate"],
        "lgd_rate": threshold["lgd_rate"],
        "champion": "lightgbm",
    }, indent=2))
    (BUNDLE / "applicants.json").write_text(json.dumps(applicants))
    (BUNDLE / "reason_templates.json").write_text(json.dumps(REASON_TEMPLATES, indent=2))

    # ---- showcase data (one bundle the Next server component imports) -----
    PUBLIC_DATA.mkdir(parents=True, exist_ok=True)
    for name in ["baseline_metrics", "cost_threshold", "fairness_audit", "monitoring_summary",
                 "reject_inference", "survival", "uplift", "api_latency"]:
        src = TABLE_DIR / f"{name}.json"
        if src.exists():
            shutil.copy(src, PUBLIC_DATA / f"{name}.json")

    profit_curve = pd.read_csv(TABLE_DIR / "profit_curve.csv")
    profit_curve = profit_curve[(profit_curve["threshold"] <= 0.55)]
    (PUBLIC_DATA / "profit_curve.json").write_text(profit_curve.round(4).to_json(orient="records"))

    monthly = pd.read_csv(TABLE_DIR / "monitoring_monthly.csv")
    keep = ["month", "income_psi", "score_psi", "region_psi", "realized_auc", "auc_drop_vs_reference"]
    (PUBLIC_DATA / "monitoring_monthly.json").write_text(
        monthly[keep].round(4).to_json(orient="records"))

    cal_preds = pd.read_parquet(MODEL_DIR / "champion_test_predictions_calibrated.parquet")
    rel = []
    for label, col in [("raw", "proba_raw"), ("calibrated", "proba_calibrated")]:
        mp, mo, cnt = reliability_curve(cal_preds[TARGET].to_numpy(), cal_preds[col].to_numpy(), n_bins=10)
        for p, o, c in zip(mp, mo, cnt):
            if c > 0:
                rel.append({"series": label, "predicted": round(float(p), 4),
                            "observed": round(float(o), 4), "n": int(c)})
    (PUBLIC_DATA / "reliability.json").write_text(json.dumps(rel))

    champ = {
        "champion": meta["champion"],
        "lightgbm": meta["lightgbm"]["test_metrics"] | {"val_auc": meta["lightgbm"]["val_auc"]},
        "catboost": meta["catboost"]["test_metrics"] | {"val_auc": meta["catboost"]["val_auc"]},
        "calibration": json.loads((MODEL_DIR / "calibration_choice.json").read_text())["metrics"],
        "n_features": len(feature_cols),
    }
    (PUBLIC_DATA / "champion.json").write_text(json.dumps(champ, indent=2))
    # a compact, PD-spanning shortlist for the demo picker (the full 1500 stay
    # queryable through /api/decision)
    gallery = sorted(gallery, key=lambda g: g["calibrated_pd"])
    shortlist = [gallery[round(i * (len(gallery) - 1) / 59)] for i in range(60)]
    (PUBLIC_DATA / "gallery.json").write_text(json.dumps(shortlist, indent=1))

    n_reject = sum(g["decision"] == "reject" for g in gallery)
    print(f"bundle written to {BUNDLE}")
    print(f"  booster.txt {(BUNDLE / 'booster.txt').stat().st_size // 1024} KB")
    print(f"  applicants.json {(BUNDLE / 'applicants.json').stat().st_size // 1024} KB  ({n} applicants)")
    print(f"showcase data -> {PUBLIC_DATA}")
    print(f"gallery: {n_reject}/{n} rejected at t={t_star:.3f}")


if __name__ == "__main__":
    main()
