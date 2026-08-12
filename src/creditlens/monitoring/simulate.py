"""Simulates 12 months of production traffic (the 2019 applicant stream
generated alongside the training pool, see creditlens.data.synth) with
built-in drift -- income distribution shifts +30% and a brand-new region
(REGION_F, unseen in training) appears -- starting mid-year. Detects the
drift with PSI/KS month over month, shows the alert firing before realized
model performance visibly degrades, and demonstrates an automated retraining
trigger recovering it.

A real deployment would not have next month's TARGET the day it happens
(outcomes lag origination by months) -- the "realized performance" series
here exists to prove the alert is *leading*, not to suggest you'd have it
in practice. Say so if you present this.

Run: python -m creditlens.monitoring.simulate
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evidently import Report
from evidently.presets import DataDriftPreset

from creditlens.data.loaders import load_raw
from creditlens.data.schema import TARGET
from creditlens.eval.metrics import compute_metrics
from creditlens.eval.splits import TEST_END, temporal_split
from creditlens.features.build_features import build_features
from creditlens.monitoring.drift import ks_drift, psi_categorical, psi_numeric, psi_severity

MODEL_DIR = Path("reports/models")
FIG_DIR = Path("reports/figures")
TABLE_DIR = Path("reports/tables")

DEGRADATION_AUC_DROP = 0.04  # alert-worthy performance drop vs reference test AUC


def _predict(model, X, cat_cols, is_catboost: bool):
    X = X.copy()
    if is_catboost:
        for c in cat_cols:
            X[c] = X[c].astype(str)
    else:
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
    calibrator = joblib.load(MODEL_DIR / "calibrator.joblib")
    with open(MODEL_DIR / "calibration_choice.json") as f:
        calib_choice = json.load(f)["chosen"]

    tables = load_raw()
    features_pl = build_features(tables)
    splits_pl = temporal_split(features_pl)
    reference = splits_pl["train"].to_pandas()
    reference_test = splits_pl["test"].to_pandas()

    prod = features_pl.filter(features_pl["APPLICATION_DATE"] > TEST_END).to_pandas()
    prod["month"] = pd.to_datetime(prod["APPLICATION_DATE"]).dt.to_period("M").astype(str)

    proba_ref_test = _predict(model, reference_test[feature_cols], cat_cols, champion_name == "catboost")
    proba_ref_test = calibrator.predict(proba_ref_test) if calib_choice == "isotonic" \
        else calibrator.predict_proba(proba_ref_test.reshape(-1, 1))[:, 1]
    reference_test_metrics = compute_metrics(reference_test[TARGET], proba_ref_test)
    reference_auc = reference_test_metrics["auc"]

    proba_ref_train = _predict(model, reference[feature_cols], cat_cols, champion_name == "catboost")
    proba_ref_train = calibrator.predict(proba_ref_train) if calib_choice == "isotonic" \
        else calibrator.predict_proba(proba_ref_train.reshape(-1, 1))[:, 1]

    rows = []
    monthly_frames = {}
    for month, g in prod.groupby("month", sort=True):
        proba = _predict(model, g[feature_cols], cat_cols, champion_name == "catboost")
        proba_cal = calibrator.predict(proba) if calib_choice == "isotonic" \
            else calibrator.predict_proba(proba.reshape(-1, 1))[:, 1]
        g = g.assign(proba_calibrated=proba_cal)
        monthly_frames[month] = g

        income_psi = psi_numeric(reference["AMT_INCOME_TOTAL"].to_numpy(), g["AMT_INCOME_TOTAL"].to_numpy())
        score_psi = psi_numeric(proba_ref_train, proba_cal)
        region_psi = psi_categorical(reference["REGION_GROUP"].to_numpy(), g["REGION_GROUP"].to_numpy())
        score_ks = ks_drift(proba_ref_train, proba_cal)

        perf = compute_metrics(g[TARGET].to_numpy(), proba_cal)
        rows.append({
            "month": month,
            "n": len(g),
            "income_psi": income_psi,
            "income_psi_severity": psi_severity(income_psi),
            "score_psi": score_psi,
            "score_psi_severity": psi_severity(score_psi),
            "region_psi": region_psi,
            "region_psi_severity": psi_severity(region_psi),
            "score_ks": score_ks,
            "new_categories_seen": sorted(set(g["REGION_GROUP"]) - set(reference["REGION_GROUP"])),
            "realized_auc": perf["auc"],
            "realized_brier": perf["brier"],
            "auc_drop_vs_reference": reference_auc - perf["auc"],
        })

    monthly = pd.DataFrame(rows)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(TABLE_DIR / "monitoring_monthly.csv", index=False)

    alert_months = monthly.loc[
        (monthly["income_psi_severity"] == "significant") | (monthly["score_psi_severity"] == "significant")
        | (monthly["region_psi_severity"] == "significant"),
        "month",
    ].tolist()
    degraded_months = monthly.loc[monthly["auc_drop_vs_reference"] >= DEGRADATION_AUC_DROP, "month"].tolist()

    first_alert = alert_months[0] if alert_months else None
    first_degraded = degraded_months[0] if degraded_months else None

    print(monthly.drop(columns=["new_categories_seen"]).to_string(index=False))
    print(f"\nreference (train-period) test AUC: {reference_auc:.4f}")
    print(f"first PSI alert fires:        {first_alert}")
    print(f"first visible AUC degradation ({DEGRADATION_AUC_DROP:+.2f} vs reference): {first_degraded}")
    if first_alert and first_degraded:
        lead_months = monthly["month"].tolist().index(first_degraded) - monthly["month"].tolist().index(first_alert)
        print(f"alert leads degradation by {lead_months} month(s)")
    new_region_month = next((m for m, g in monthly_frames.items() if (g["REGION_GROUP"] == "REGION_F").any()), None)
    print(f"REGION_F (unseen at training time) first appears in: {new_region_month}")

    # --- automated retraining trigger: 2 consecutive significant score-PSI
    # months -> retrain on train+val+prod-months-seen-so-far, re-evaluate on
    # the remaining held-out prod months.
    sig = (monthly["score_psi_severity"] == "significant").to_numpy()
    trigger_idx = None
    for i in range(1, len(sig)):
        if sig[i] and sig[i - 1]:
            trigger_idx = i
            break

    retrain_result = None
    if trigger_idx is not None:
        trigger_month = monthly["month"].iloc[trigger_idx]
        print(f"\nretraining trigger fired after 2 consecutive significant score-PSI months (at {trigger_month})")
        months_sorted = monthly["month"].tolist()
        retrain_months = months_sorted[: trigger_idx + 1]
        holdout_months = months_sorted[trigger_idx + 1:]

        import lightgbm as lgb

        stale_hist = pd.concat(
            [splits_pl["train"].to_pandas(), splits_pl["val"].to_pandas()], ignore_index=True,
        )
        fresh = pd.concat([monthly_frames[m] for m in retrain_months], ignore_index=True)
        train_aug = pd.concat([stale_hist, fresh], ignore_index=True)
        X_aug = train_aug[feature_cols].copy()
        for c in cat_cols:
            X_aug[c] = X_aug[c].astype("category")
        y_aug = train_aug[TARGET]
        # naive retraining on blended data dilutes the ~2 months of
        # post-recalibration examples against ~19 months of stale
        # pre-recalibration history, so it barely learns the new EXT_SOURCE
        # regime -- recency weighting (upweight the fresh, drift-affected
        # months) is the standard fix and is what actually lets retraining
        # recover the drifted relationship rather than average over it.
        sample_weight = np.concatenate([
            np.ones(len(stale_hist)), np.full(len(fresh), 8.0),
        ])

        retrain_model = lgb.LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05, is_unbalance=True, verbosity=-1,
            random_state=42,
        )
        retrain_model.fit(X_aug, y_aug, sample_weight=sample_weight)

        if holdout_months:
            holdout = pd.concat([monthly_frames[m] for m in holdout_months], ignore_index=True)
            X_hold = holdout[feature_cols].copy()
            for c in cat_cols:
                X_hold[c] = X_hold[c].astype("category")
            # both raw (uncalibrated) so the comparison isolates the effect of
            # retraining itself; a real retrain pipeline would also refit
            # calibration on the new model, exactly as creditlens.models.calibrate
            # does for the original champion -- out of scope for this demo.
            proba_old_raw = _predict(model, holdout[feature_cols], cat_cols, champion_name == "catboost")
            proba_new_raw = retrain_model.predict_proba(X_hold)[:, 1]
            metrics_old = compute_metrics(holdout[TARGET], proba_old_raw)
            metrics_new = compute_metrics(holdout[TARGET], proba_new_raw)
            retrain_result = {
                "trigger_month": trigger_month,
                "holdout_months": holdout_months,
                "before_retrain_raw": metrics_old,
                "after_retrain_raw": metrics_new,
            }
            print(f"held-out months {holdout_months} (both raw/uncalibrated for a clean comparison):")
            print(f"  before retrain (old model): "
                  f"AUC={metrics_old['auc']:.4f}  Brier={metrics_old['brier']:.4f}  ECE={metrics_old['ece']:.4f}")
            print(f"  after retrain  (refit on data incl. drifted months): "
                  f"AUC={metrics_new['auc']:.4f}  Brier={metrics_new['brier']:.4f}  ECE={metrics_new['ece']:.4f}")

    # --- Evidently drift report: reference (train) vs full drifted period
    drifted = prod[prod["month"] >= (first_alert or monthly["month"].iloc[len(monthly) // 2])]
    cols_for_report = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "dti_ratio", "ext_source_mean", "REGION_GROUP"]
    report = Report([DataDriftPreset()])
    result = report.run(
        reference_data=reference[cols_for_report], current_data=drifted[cols_for_report],
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    result.save_html(str(FIG_DIR / "evidently_drift_report.html"))
    print(f"Wrote {FIG_DIR / 'evidently_drift_report.html'}")

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(monthly["month"], monthly["score_psi"], "o-", color="#2563eb", label="score PSI")
    ax1.plot(monthly["month"], monthly["income_psi"], "s-", color="#0891b2", label="income PSI")
    ax1.axhline(0.25, color="#dc2626", linestyle="--", alpha=0.6, label="PSI significant (0.25)")
    ax1.axhline(0.10, color="#f59e0b", linestyle="--", alpha=0.6, label="PSI moderate (0.10)")
    ax1.set_ylabel("PSI")
    ax1.set_xlabel("month")
    ax1.tick_params(axis="x", rotation=45)
    ax2 = ax1.twinx()
    ax2.plot(monthly["month"], monthly["realized_auc"], "^-", color="#16a34a", label="realized AUC")
    ax2.axhline(reference_auc, color="#16a34a", linestyle=":", alpha=0.6, label="reference AUC")
    ax2.set_ylabel("realized AUC")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
    ax1.set_title("Drift detection (PSI) vs. realized performance decay, 2019 production stream")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "monitoring_drift.png", dpi=130)
    print(f"Wrote {FIG_DIR / 'monitoring_drift.png'}")

    with open(TABLE_DIR / "monitoring_summary.json", "w") as f:
        json.dump({
            "reference_auc": reference_auc,
            "first_alert_month": first_alert,
            "first_degraded_month": first_degraded,
            "new_region_first_seen": new_region_month,
            "retrain_result": retrain_result,
        }, f, indent=2, default=str)


if __name__ == "__main__":
    main()
