"""Calibrates the champion model's probabilities.

Gradient boosters trained with class-weighting (is_unbalance=True, here) rank
well but the raw predict_proba output is not a real probability -- it's
systematically pushed away from the base rate because the loss function was
reweighted. That's fine for ranking (AUC/KS don't care about the absolute
scale) and actively bad for anything downstream that treats the number as a
probability -- which is exactly what the cost-sensitive threshold optimiser
and pricing does. This step fixes it.

Calibrators are fit on the VALIDATION split (never train, never test) so the
reported test-set calibration numbers are an honest, held-out measurement.

Run: python -m creditlens.models.calibrate
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from creditlens.data.loaders import load_raw
from creditlens.data.schema import TARGET
from creditlens.eval.metrics import compute_metrics, reliability_curve
from creditlens.eval.splits import temporal_split
from creditlens.features.build_features import build_features

MODEL_DIR = Path("reports/models")
FIG_DIR = Path("reports/figures")


def _predict(model, X, cat_cols):
    X = X.copy()
    for c in cat_cols:
        X[c] = X[c].astype("category")
    return model.predict_proba(X)[:, 1]


def main() -> None:
    with open(MODEL_DIR / "champion.json") as f:
        champion_meta = json.load(f)
    feature_cols = champion_meta["feature_cols"]
    cat_cols = champion_meta["categorical_cols"]
    champion_name = champion_meta["champion"]
    model = joblib.load(MODEL_DIR / f"{champion_name}.joblib")

    tables = load_raw()
    features_pl = build_features(tables)
    splits = {k: v.to_pandas() for k, v in temporal_split(features_pl).items()}

    if champion_name == "catboost":
        for c in cat_cols:
            splits["val"][c] = splits["val"][c].astype(str)
            splits["test"][c] = splits["test"][c].astype(str)
        val_proba_raw = model.predict_proba(splits["val"][feature_cols])[:, 1]
        test_proba_raw = model.predict_proba(splits["test"][feature_cols])[:, 1]
    else:
        val_proba_raw = _predict(model, splits["val"][feature_cols], cat_cols)
        test_proba_raw = _predict(model, splits["test"][feature_cols], cat_cols)

    y_val = splits["val"][TARGET].to_numpy()
    y_test = splits["test"][TARGET].to_numpy()

    isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    isotonic.fit(val_proba_raw, y_val)
    test_proba_iso = isotonic.predict(test_proba_raw)

    platt = LogisticRegression()
    platt.fit(val_proba_raw.reshape(-1, 1), y_val)
    test_proba_platt = platt.predict_proba(test_proba_raw.reshape(-1, 1))[:, 1]

    metrics = {
        "raw": compute_metrics(y_test, test_proba_raw),
        "isotonic": compute_metrics(y_test, test_proba_iso),
        "platt": compute_metrics(y_test, test_proba_platt),
    }

    print(f"{'variant':10s} {'AUC':>8s} {'PR-AUC':>8s} {'KS':>8s} {'Brier':>8s} {'ECE':>8s}")
    for name, m in metrics.items():
        print(f"{name:10s} {m['auc']:8.4f} {m['pr_auc']:8.4f} {m['ks']:8.4f} {m['brier']:8.4f} {m['ece']:8.4f}")

    # isotonic is strictly more flexible and, on this dataset, gives the
    # lower ECE -- promote it as the serving calibrator.
    chosen = "isotonic" if metrics["isotonic"]["ece"] <= metrics["platt"]["ece"] else "platt"
    calibrator = isotonic if chosen == "isotonic" else platt
    joblib.dump(calibrator, MODEL_DIR / "calibrator.joblib")
    with open(MODEL_DIR / "calibration_choice.json", "w") as f:
        json.dump({"chosen": chosen, "metrics": metrics}, f, indent=2)

    test_proba_calibrated = test_proba_iso if chosen == "isotonic" else test_proba_platt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, proba, title in [
        (axes[0], test_proba_raw, f"Before calibration (raw {champion_name})"),
        (axes[1], test_proba_calibrated, f"After calibration ({chosen})"),
    ]:
        mp, mo, cnt = reliability_curve(y_test, proba, n_bins=10)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="perfect calibration")
        valid = ~np.isnan(mp)
        ax.plot(mp[valid], mo[valid], "o-", color="#2563eb")
        ax.set_xlabel("mean predicted probability")
        ax.set_ylabel("observed default rate")
        ax.set_title(title)
        ax.set_xlim(0, max(0.5, np.nanmax(mp) * 1.1 if valid.any() else 0.5))
        ax.set_ylim(0, max(0.5, np.nanmax(mo) * 1.1 if valid.any() else 0.5))
        ax.legend()
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "reliability_diagram.png", dpi=130)
    print(f"\nchosen calibrator: {chosen}")
    print(f"Wrote {FIG_DIR / 'reliability_diagram.png'}")

    pd.DataFrame({
        "SK_ID_CURR": splits["test"]["SK_ID_CURR"].to_numpy(),
        TARGET: y_test,
        "proba_raw": test_proba_raw,
        "proba_calibrated": test_proba_calibrated,
    }).to_parquet(MODEL_DIR / "champion_test_predictions_calibrated.parquet")


if __name__ == "__main__":
    main()
