"""Survival analysis: time-to-default, not just default-yes/no.

The champion model answers "will this applicant default (within the
performance window)?". A lender provisioning under IFRS 9 / CECL also needs
"*when*?" -- expected credit loss is a function of the default timing, and a
loan that defaults in month 3 is a very different exposure from one that
defaults in month 22. This script models the hazard directly, using the
follow-up columns the synthetic generator emits (MONTHS_ON_BOOK,
DEFAULT_EVENT -- some eventual defaulters are right-censored before their
default is observed, exactly as in a real book).

  1. Kaplan-Meier survival curves by champion-PD decile + a log-rank test
     (does the PD score actually stratify *timing*, or only lifetime odds?).
  2. A Cox proportional-hazards model on the numeric feature set; Harrell's
     C-index on the test split, compared with the champion's binary AUC on
     the same applicants.
  3. A term structure of cumulative default incidence (6 / 12 / 18 / 24
     months) by risk band -- the output the binary model structurally cannot
     produce.

Run: python -m creditlens.models.survival
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight, survdiff

from creditlens.data.loaders import load_raw, using_real_data
from creditlens.data.schema import TARGET
from creditlens.eval.metrics import compute_metrics, concordance_index
from creditlens.eval.splits import temporal_split
from creditlens.features.build_features import build_features
from creditlens.models.feature_list import (
    CATEGORICAL_FEATURES,
    get_model_feature_columns,
    get_numeric_feature_columns,
)

MODEL_DIR = Path("reports/models")
FIG_DIR = Path("reports/figures")
TABLE_DIR = Path("reports/tables")

HORIZONS = [6, 12, 18, 24]
N_DECILES = 10


def _champion_pd(features_pl, splits: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    """Calibrated PD per applicant from the saved champion, or -- if the
    champion stage hasn't run -- a quick standalone LightGBM so this script
    still works on its own."""
    feature_cols = get_model_feature_columns(features_pl)
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in feature_cols]

    champ_path = MODEL_DIR / "champion.json"
    if champ_path.exists():
        meta = json.loads(champ_path.read_text())
        feature_cols, cat_cols = meta["feature_cols"], meta["categorical_cols"]
        model = joblib.load(MODEL_DIR / f"{meta['champion']}.joblib")
        calibrator = joblib.load(MODEL_DIR / "calibrator.joblib")
        calib_choice = json.loads((MODEL_DIR / "calibration_choice.json").read_text())["chosen"]
        is_cat = meta["champion"] == "catboost"

        def score(df: pd.DataFrame) -> np.ndarray:
            X = df[feature_cols].copy()
            for c in cat_cols:
                X[c] = X[c].astype(str) if is_cat else X[c].astype("category")
            raw = model.predict_proba(X)[:, 1]
            return (calibrator.predict(raw) if calib_choice == "isotonic"
                    else calibrator.predict_proba(raw.reshape(-1, 1))[:, 1])

        return {k: score(v) for k, v in splits.items()}

    print("(no saved champion -- training a quick LightGBM for the PD deciles)")
    Xtr = splits["train"][feature_cols].copy()
    for c in cat_cols:
        Xtr[c] = Xtr[c].astype("category")
    quick = lgb.LGBMClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                               is_unbalance=True, verbosity=-1, random_state=42)
    quick.fit(Xtr, splits["train"][TARGET], categorical_feature=cat_cols)

    def score(df: pd.DataFrame) -> np.ndarray:
        X = df[feature_cols].copy()
        for c in cat_cols:
            X[c] = X[c].astype("category")
        return quick.predict_proba(X)[:, 1]

    return {k: score(v) for k, v in splits.items()}


def _km_by_band(dur: np.ndarray, evt: np.ndarray, band: np.ndarray) -> dict:
    out = {}
    for b in sorted(np.unique(band)):
        m = band == b
        sf = SurvfuncRight(dur[m], evt[m])
        cif = {}
        for h in HORIZONS:
            idx = np.searchsorted(sf.surv_times, h, side="right") - 1
            surv_at_h = sf.surv_prob[idx] if idx >= 0 else 1.0
            cif[str(h)] = float(1.0 - surv_at_h)
        try:
            median = float(sf.quantile(0.5))
            median = median if np.isfinite(median) else None
        except Exception:
            median = None  # S(t) never reaches 0.5 within follow-up (low default rate)
        out[int(b)] = {"n": int(m.sum()), "events": int(evt[m].sum()),
                       "median_survival_months": median, "cif_at_horizon": cif}
    return out


def _cox(splits: dict[str, pd.DataFrame], features_pl):
    numeric_cols = get_numeric_feature_columns(features_pl)

    def design(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        X = df[numeric_cols].astype(float)
        return X, df["MONTHS_ON_BOOK"].to_numpy(dtype=float), df["DEFAULT_EVENT"].to_numpy(dtype=float)

    Xtr, dur_tr, evt_tr = design(splits["train"])
    med = Xtr.median()
    std = Xtr.std().replace(0.0, 1.0)
    keep = [c for c in numeric_cols if Xtr[c].std() > 0]
    Xtr_s = ((Xtr[keep].fillna(med[keep])) - med[keep]) / std[keep]

    rslt = PHReg(dur_tr, Xtr_s.to_numpy(), status=evt_tr).fit()

    Xte, dur_te, evt_te = design(splits["test"])
    Xte_s = ((Xte[keep].fillna(med[keep])) - med[keep]) / std[keep]
    risk_te = Xte_s.to_numpy() @ rslt.params

    c_index = concordance_index(dur_te, evt_te, risk_te)
    coefs = dict(sorted(zip(keep, rslt.params), key=lambda t: abs(t[1]), reverse=True)[:10])
    return c_index, coefs, risk_te


def main() -> None:
    if using_real_data():
        print("Real Kaggle data has no loan-level follow-up / timing fields -- survival "
              "analysis is a synthetic-data-only demonstration here. Skipping.")
        return

    tables = load_raw()
    features_pl = build_features(tables)
    splits_pl = temporal_split(features_pl)
    splits = {k: v.to_pandas() for k, v in splits_pl.items()}

    pd_by_split = _champion_pd(features_pl, splits)

    test = splits["test"]
    dur = test["MONTHS_ON_BOOK"].to_numpy(dtype=float)
    evt = test["DEFAULT_EVENT"].to_numpy(dtype=float)
    pd_test = pd_by_split["test"]
    decile = pd.qcut(pd_test, N_DECILES, labels=False, duplicates="drop")

    print(f"test split: {len(test):,} applicants, {int(evt.sum()):,} observed defaults, "
          f"{(evt == 0).mean():.1%} right-censored")

    # ---- 1. Kaplan-Meier by PD decile + log-rank ----------------------------
    km = _km_by_band(dur, evt, decile)
    chisq, pval, *_ = survdiff(dur, evt, decile)
    print(f"\nlog-rank across PD deciles: chi-square={chisq:.1f}  p={pval:.2e}")
    print(f"{'decile':>6s} {'n':>6s} {'events':>7s}   CIF@12mo   CIF@24mo")
    for d, row in km.items():
        print(f"{d:6d} {row['n']:6d} {row['events']:7d}      "
              f"{row['cif_at_horizon']['12']:.3f}      {row['cif_at_horizon']['24']:.3f}")

    # ---- 2. Cox proportional hazards --------------------------------------
    c_index, cox_coefs, _ = _cox(splits, features_pl)
    champ_auc = compute_metrics(test[TARGET].to_numpy(), pd_test)["auc"]
    print(f"\nCox PH C-index (test):        {c_index:.4f}")
    print(f"champion binary AUC (test):   {champ_auc:.4f}   (~C-index on the uncensored binary label)")
    print("top Cox coefficients (standardised, |largest|):")
    for name, coef in list(cox_coefs.items())[:6]:
        print(f"  {name:32s} {coef:+.3f}")

    # ---- 3. term structure ------------------------------------------------
    ordered = sorted(km)
    lo, mid, hi = km[ordered[0]], km[ordered[len(ordered) // 2]], km[ordered[-1]]
    print(f"\ncumulative default incidence by month, {'lowest':>7s} / {'median':>7s} / {'highest':>7s} PD decile")
    for h in HORIZONS:
        print(f"  {h:2d}mo   {lo['cif_at_horizon'][str(h)]:.3f}   "
              f"{mid['cif_at_horizon'][str(h)]:.3f}   {hi['cif_at_horizon'][str(h)]:.3f}")

    report = {
        "n_test": int(len(test)),
        "observed_defaults": int(evt.sum()),
        "censored_fraction": float((evt == 0).mean()),
        "logrank_chisq": float(chisq),
        "logrank_pvalue": float(pval),
        "cox_c_index": float(c_index),
        "champion_binary_auc": float(champ_auc),
        "cox_top_coefficients": {k: float(v) for k, v in cox_coefs.items()},
        "km_by_pd_decile": km,
    }
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLE_DIR / "survival.json", "w") as f:
        json.dump(report, f, indent=2)

    # ---- figures --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5.5))
    cmap = plt.cm.RdYlGn_r
    for d in km:
        m = decile == d
        sf = SurvfuncRight(dur[m], evt[m])
        ax.step(sf.surv_times, sf.surv_prob, where="post",
                color=cmap(d / (len(km) - 1)), alpha=0.9,
                label=f"decile {d}" if d in (0, len(km) // 2, len(km) - 1) else None)
    ax.set_xlabel("months on book")
    ax.set_ylabel("survival probability S(t) = P(no default by t)")
    ax.set_title(f"Kaplan-Meier by champion-PD decile (log-rank p={pval:.1e})")
    ax.set_xlim(0, 24)
    ax.legend()
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "survival_km_by_decile.png", dpi=130)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for label, row, color in [("lowest PD decile", lo, "#16a34a"),
                              ("median PD decile", mid, "#f59e0b"),
                              ("highest PD decile", hi, "#dc2626")]:
        ax.plot(HORIZONS, [row["cif_at_horizon"][str(h)] for h in HORIZONS],
                "o-", color=color, label=label)
    ax.set_xlabel("months since origination")
    ax.set_ylabel("cumulative probability of default")
    ax.set_title("Default term structure by risk band (what a binary PD can't give you)")
    ax.set_xticks(HORIZONS)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "survival_term_structure.png", dpi=130)

    print(f"\nWrote {TABLE_DIR / 'survival.json'}, {FIG_DIR / 'survival_km_by_decile.png'}, "
          f"{FIG_DIR / 'survival_term_structure.png'}")


if __name__ == "__main__":
    main()
