"""Reject inference: the champion pipeline (like every model in this repo)
trains on applicants whose repayment outcome is known -- i.e. applicants a
lender *approved*. The through-the-door population a deployed model actually
scores includes the ones the incumbent policy rejected, and those are not a
random sample: they are enriched for risk and under-cover part of feature
space. A model fit only on accepts extrapolates into that region blind.

This script quantifies the damage and three standard corrections, using the
one thing a real lender never has: the true outcome for the rejects too
(the synthetic generator knows it -- see creditlens.data.synth
_gen_portfolio_dynamics, HIST_APPROVED). Every model is scored on the
temporal *test* split against true labels, overall and on the reject region.

  oracle        -- trained on all applicants with true labels (unattainable
                   ceiling: this is what you'd get if rejects were labelled).
  accept-only   -- trained on approved applicants only (the status quo).
  hard-cutoff   -- accept-only + rejects given a hard inferred 0/1 label by
                   thresholding the accept-only score (classic augmentation).
  parcelling    -- accept-only + each reject entered twice, weighted p-hat as
                   "bad" and (1 - p-hat) as "good" (fuzzy augmentation).
  reweighting   -- accept-only, approved rows reweighted by inverse
                   acceptance propensity (corrects covariate shift, invents
                   no labels).

Run: python -m creditlens.eval.reject_inference
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from creditlens.data.loaders import load_raw, using_real_data
from creditlens.data.schema import TARGET
from creditlens.eval.metrics import compute_metrics
from creditlens.eval.splits import temporal_split
from creditlens.features.build_features import build_features
from creditlens.models.feature_list import CATEGORICAL_FEATURES, get_model_feature_columns

FIG_DIR = Path("reports/figures")
TABLE_DIR = Path("reports/tables")

# domain assumption used only by the hard-cutoff method: rejected applicants
# are taken to be ~2x as likely to go bad as approved ones (a standard
# scorecard-industry rule of thumb when no reject outcomes are available).
REJECT_BAD_RATE_MULTIPLE = 2.0

_QUICK_PARAMS = dict(
    n_estimators=300, max_depth=5, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, is_unbalance=True,
    verbosity=-1, random_state=42,
)


def _prep(df: pd.DataFrame, feature_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    X = df[feature_cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype("category")
    return X


def _fit(X: pd.DataFrame, y, cat_cols: list[str], sample_weight=None) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(**_QUICK_PARAMS)
    model.fit(X, y, categorical_feature=cat_cols, sample_weight=sample_weight)
    return model


def _evaluate(model, X_eval: pd.DataFrame, y_eval: np.ndarray) -> dict:
    return compute_metrics(y_eval, model.predict_proba(X_eval)[:, 1])


def _gap_closed(accept: float, method: float, oracle: float) -> float:
    """Fraction of the accept-only -> oracle gap a method recovers, for a
    higher-is-better metric. ~1.0 = closes it; negative = made it worse."""
    denom = oracle - accept
    if abs(denom) < 1e-6:
        return float("nan")
    return float((method - accept) / denom)


def main() -> None:
    if using_real_data():
        print("Real Kaggle data has no HIST_APPROVED flag (rejects were never published) -- "
              "reject inference is a synthetic-data-only demonstration here. Skipping.")
        return

    tables = load_raw()
    features = build_features(tables)
    splits = temporal_split(features)
    pool = pd.concat([splits["train"].to_pandas(), splits["val"].to_pandas()], ignore_index=True)
    test = splits["test"].to_pandas()

    feature_cols = get_model_feature_columns(features)
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in feature_cols]

    approved = pool["HIST_APPROVED"].to_numpy().astype(bool)
    y_pool = pool[TARGET].to_numpy()
    print(f"training pool: {len(pool):,} applicants, {approved.mean():.1%} approved by the incumbent")
    print(f"true default rate -- approved: {y_pool[approved].mean():.3f}   "
          f"rejected: {y_pool[~approved].mean():.3f}   "
          f"(lift {y_pool[~approved].mean() / y_pool[approved].mean():.2f}x)")

    X_pool = _prep(pool, feature_cols, cat_cols)
    X_acc, y_acc = X_pool[approved], y_pool[approved]
    X_rej = X_pool[~approved]

    y_test = test[TARGET].to_numpy()
    X_test = _prep(test, feature_cols, cat_cols)
    test_rej = ~test["HIST_APPROVED"].to_numpy().astype(bool)

    # ---- models --------------------------------------------------------------
    models: dict[str, lgb.LGBMClassifier] = {}
    models["oracle"] = _fit(X_pool, y_pool, cat_cols)
    accept_only = _fit(X_acc, y_acc, cat_cols)
    models["accept_only"] = accept_only

    # hard cutoff: label the worst-scoring rejects "bad" so the reject bad
    # rate equals MULTIPLE x the approved bad rate
    rej_score = accept_only.predict_proba(X_rej)[:, 1]
    target_bad_rate = min(1.0, REJECT_BAD_RATE_MULTIPLE * y_acc.mean())
    cut = np.quantile(rej_score, 1.0 - target_bad_rate)
    y_rej_hard = (rej_score >= cut).astype(int)
    models["hard_cutoff"] = _fit(
        pd.concat([X_acc, X_rej]), np.concatenate([y_acc, y_rej_hard]), cat_cols,
    )

    # parcelling: each reject counted as bad (weight p) and good (weight 1 - p)
    X_parcel = pd.concat([X_acc, X_rej, X_rej], ignore_index=True)
    y_parcel = np.concatenate([y_acc, np.ones(len(X_rej), int), np.zeros(len(X_rej), int)])
    w_parcel = np.concatenate([np.ones(len(X_acc)), rej_score, 1.0 - rej_score])
    models["parcelling"] = _fit(X_parcel, y_parcel, cat_cols, sample_weight=w_parcel)

    # reweighting: inverse acceptance-propensity weights on the approved rows
    propensity = lgb.LGBMClassifier(**_QUICK_PARAMS)
    propensity.fit(X_pool, approved.astype(int), categorical_feature=cat_cols)
    p_acc = np.clip(propensity.predict_proba(X_acc)[:, 1], 0.05, 0.95)
    models["reweighting"] = _fit(X_acc, y_acc, cat_cols, sample_weight=1.0 / p_acc)

    # ---- evaluation on the temporal test split, true labels -----------------
    # Ranking quality (AUC/PR-AUC/KS) is the honest thing to compare here: the
    # models are raw and class-weighted, so absolute Brier/ECE are noisy and a
    # real pipeline recalibrates anyway (creditlens.models.calibrate). The
    # question reject inference answers is whether discrimination in the
    # never-seen reject region can be recovered.
    report: dict = {
        "reject_bad_rate_multiple": REJECT_BAD_RATE_MULTIPLE,
        "selection_bias": {
            "incumbent_approval_rate": float(approved.mean()),
            "approved_default_rate": float(y_pool[approved].mean()),
            "rejected_default_rate": float(y_pool[~approved].mean()),
            "risk_lift_rejected_vs_approved": float(
                y_pool[~approved].mean() / y_pool[approved].mean()
            ),
        },
        "overall": {}, "reject_region": {},
    }
    for name, model in models.items():
        report["overall"][name] = _evaluate(model, X_test, y_test)
        report["reject_region"][name] = _evaluate(model, X_test[test_rej], y_test[test_rej])

    def _fmt(d: dict) -> str:
        return f"AUC={d['auc']:.4f}  PR-AUC={d['pr_auc']:.4f}  KS={d['ks']:.4f}"

    for region in ("overall", "reject_region"):
        print(f"\n-- test split, {region.replace('_', ' ')} --")
        for name in models:
            print(f"  {name:12s} {_fmt(report[region][name])}")

    gap = {}
    for region in ("overall", "reject_region"):
        acc, orc = report[region]["accept_only"], report[region]["oracle"]
        gap[region] = {
            name: {
                metric: _gap_closed(acc[metric], report[region][name][metric], orc[metric])
                for metric in ("auc", "pr_auc", "ks")
            }
            for name in ("hard_cutoff", "parcelling", "reweighting")
        }
    report["fraction_of_accept_only_to_oracle_gap_closed"] = gap

    print("\n-- fraction of the accept-only -> oracle ranking gap closed (reject region) --")
    for name, g in gap["reject_region"].items():
        print(f"  {name:12s} AUC {g['auc']:+.2f}   PR-AUC {g['pr_auc']:+.2f}   KS {g['ks']:+.2f}")

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLE_DIR / "reject_inference.json", "w") as f:
        json.dump(report, f, indent=2)

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    s_acc = accept_only.predict_proba(X_test[~test_rej])[:, 1]
    s_rej = accept_only.predict_proba(X_test[test_rej])[:, 1]
    bins = np.linspace(0, max(s_acc.max(), s_rej.max()), 40)
    axes[0].hist(s_acc, bins=bins, density=True, alpha=0.6, label="approved region", color="#2563eb")
    axes[0].hist(s_rej, bins=bins, density=True, alpha=0.6, label="rejected region", color="#dc2626")
    axes[0].set_xlabel("accept-only model predicted PD")
    axes[0].set_ylabel("density")
    axes[0].set_title("Score shift: the reject region the accept-only model never trained on")
    axes[0].legend()

    order = ["accept_only", "reweighting", "hard_cutoff", "parcelling", "oracle"]
    colors = ["#dc2626", "#a855f7", "#0891b2", "#f59e0b", "#16a34a"]
    aucs = [report["reject_region"][n]["auc"] for n in order]
    axes[1].bar(range(len(order)), aucs, color=colors)
    axes[1].axhline(report["reject_region"]["accept_only"]["auc"], color="#dc2626", ls="--", alpha=0.5)
    axes[1].axhline(report["reject_region"]["oracle"]["auc"], color="#16a34a", ls="--", alpha=0.5)
    axes[1].set_xticks(range(len(order)))
    axes[1].set_xticklabels(order, rotation=20, ha="right")
    axes[1].set_ylim(min(aucs) - 0.01, max(aucs) + 0.005)
    axes[1].set_ylabel("test AUC on the reject region")
    axes[1].set_title("Recovering discrimination where the accept-only model is blind")

    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "reject_inference.png", dpi=130)
    print(f"\nWrote {TABLE_DIR / 'reject_inference.json'} and {FIG_DIR / 'reject_inference.png'}")


if __name__ == "__main__":
    main()
