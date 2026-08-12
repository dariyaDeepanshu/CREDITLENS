"""Fairlearn-based disparate-impact audit of the champion model's decisions,
plus one mitigation (per-group threshold optimisation via
fairlearn.postprocessing.ThresholdOptimizer, equalized-odds constraint).

Protected attributes audited: REGION_GROUP, CODE_GENDER, AGE_BAND. None of
these are model inputs (see docs/LEAKAGE.md #3) -- they are looked up
purely for the audit, exactly as a real fair-lending review would (using
information the lender holds but must not feed to the underwriting model).

Decision rule under audit: approve if calibrated p(default) < cost-optimal
threshold (from creditlens.models.cost_threshold). "Positive" in the
fairlearn sense = predicted default = reject, so:
  - true_positive_rate  = P(reject | actually defaulted, group)   -- catching bad risk
  - false_positive_rate = P(reject | actually good, group)        -- wrongly denying credit
FPR parity is the metric with the real social stakes here: it's the rate at
which creditworthy applicants in a group are wrongly turned away.

IMPORTANT — legal caveat, not a footnote: ThresholdOptimizer produces
*group-specific decision thresholds*, i.e. it would approve/reject the same
predicted probability differently depending on an applicant's protected
group membership. In most real lending jurisdictions (UK Equality Act, US
ECOA/Reg B) that is a form of disparate treatment and is not generally a
legally deployable mitigation on its own, even though it satisfies
"equalized odds" as a statistical property. It's included here to make the
accuracy-fairness trade-off concrete and measurable, not as a recommended
production technique -- see the discussion this script prints and
docs/MODEL_CARD.md for what would actually be deployable (proxy-feature
removal, applicant-blind single threshold + subgroup monitoring, or
fairness-constrained training that never sees the protected attribute).

Run: python -m creditlens.fairness.audit
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score

from creditlens.data.loaders import load_raw
from creditlens.data.schema import TARGET
from creditlens.features.build_features import build_features
from creditlens.models.cost_threshold import LGD_RATE, NET_MARGIN_RATE

MODEL_DIR = Path("reports/models")
TABLE_DIR = Path("reports/tables")

PROTECTED_COLS = ["REGION_GROUP", "CODE_GENDER", "AGE_BAND"]


class PassthroughProbaEstimator(BaseEstimator, ClassifierMixin):
    """A "model" whose single input column already IS p(default). Lets
    fairlearn.postprocessing operate on our precomputed calibrated
    probabilities without re-running the champion model."""

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = np.asarray(X)[:, 0]
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (np.asarray(X)[:, 0] >= 0.5).astype(int)


def _business_profit(y_true, approve, credit) -> float:
    margin = NET_MARGIN_RATE * credit
    loss = LGD_RATE * credit
    profit_if_approved = np.where(y_true == 0, margin, -loss)
    return float(profit_if_approved[approve].sum() / len(y_true))


def _group_metrics(y_true, reject_pred, groups, group_col: str = "group") -> pd.DataFrame:
    mf = MetricFrame(
        metrics={
            "selection_rate_approve": lambda yt, yp: 1 - selection_rate(yt, yp),
            "tpr_reject_given_default": true_positive_rate,
            "fpr_reject_given_good": false_positive_rate,
            "accuracy": accuracy_score,
        },
        y_true=y_true, y_pred=reject_pred,
        sensitive_features=pd.Series(groups, name=group_col),
    )
    return mf.by_group.reset_index()


def _calibration_within_group(y_true, proba, groups) -> pd.DataFrame:
    df = pd.DataFrame({"group": groups, "y": y_true, "p": proba})
    g = df.groupby("group").agg(
        n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean"),
    )
    g["calibration_gap"] = g["mean_predicted"] - g["observed_rate"]
    return g.reset_index()


def main() -> None:
    with open(TABLE_DIR / "cost_threshold.json") as f:
        threshold = json.load(f)["empirical_optimal_threshold"]

    preds = pd.read_parquet(MODEL_DIR / "champion_test_predictions_calibrated.parquet")
    tables = load_raw()
    features = build_features(tables).to_pandas()

    preds = preds.merge(features[["SK_ID_CURR", "AMT_CREDIT"] + PROTECTED_COLS], on="SK_ID_CURR", how="left")
    y_test = preds[TARGET].to_numpy()
    proba_test = preds["proba_calibrated"].to_numpy()
    credit_test = preds["AMT_CREDIT"].to_numpy()
    approve_test = proba_test < threshold
    reject_test = (~approve_test).astype(int)

    report: dict = {"threshold": threshold, "baseline": {}, "mitigated": {}}

    print("=" * 78)
    print("BASELINE (single global threshold, no fairness mitigation)")
    print("=" * 78)
    for col in PROTECTED_COLS:
        groups = preds[col].to_numpy()
        gm = _group_metrics(y_test, reject_test, groups, group_col=col)
        cal = _calibration_within_group(y_test, proba_test, groups)
        merged = gm.merge(cal, left_on=col, right_on="group").drop(columns="group")
        print(f"\n-- by {col} --")
        print(merged.to_string(index=False))
        report["baseline"][col] = merged.to_dict(orient="records")

    overall_profit_baseline = _business_profit(y_test, approve_test, credit_test)
    overall_acc_baseline = accuracy_score(y_test, reject_test)
    report["baseline"]["overall_profit_per_applicant"] = overall_profit_baseline
    report["baseline"]["overall_accuracy"] = overall_acc_baseline
    print(f"\noverall: profit/applicant={overall_profit_baseline:.2f}  accuracy={overall_acc_baseline:.4f}")

    # ---- mitigation: per-group threshold optimisation on REGION_GROUP ----
    # ThresholdOptimizer needs calibrated probabilities; reusing the
    # isotonic/platt fit from calibrate.py is out of scope here, so instead
    # we split the test set itself in half (fit ThresholdOptimizer on one
    # half, evaluate on the other) to keep this script self-contained while
    # still never fitting and evaluating on the same rows.
    rng = np.random.default_rng(0)
    n = len(y_test)
    fit_idx = rng.choice(n, size=n // 2, replace=False)
    eval_mask = np.ones(n, dtype=bool)
    eval_mask[fit_idx] = False

    region_test = preds["REGION_GROUP"].to_numpy()
    to = ThresholdOptimizer(
        estimator=PassthroughProbaEstimator(),
        constraints="equalized_odds",
        # plain accuracy_score degenerates to "approve everyone" under class
        # imbalance (that trivially satisfies equalized odds too, since
        # TPR=FPR=0 for every group) -- balanced_accuracy_score is the
        # standard fix and forces the optimizer to actually trade off both
        # classes.
        objective="balanced_accuracy_score",
        predict_method="predict_proba",
        prefit=False,
    )
    to.fit(
        X=proba_test[fit_idx].reshape(-1, 1), y=y_test[fit_idx],
        sensitive_features=region_test[fit_idx],
    )
    reject_mitigated = to.predict(
        X=proba_test[eval_mask].reshape(-1, 1),
        sensitive_features=region_test[eval_mask],
        random_state=42,
    )
    approve_mitigated = (1 - reject_mitigated).astype(bool)

    y_eval = y_test[eval_mask]
    credit_eval = credit_test[eval_mask]
    region_eval = region_test[eval_mask]

    print("\n" + "=" * 78)
    print("MITIGATED (ThresholdOptimizer, equalized_odds, per REGION_GROUP)")
    print("  -- evaluated on a held-out half of the test split, fit on the other half")
    print("=" * 78)
    gm_mit = _group_metrics(y_eval, reject_mitigated, region_eval)
    print(gm_mit.to_string(index=False))
    profit_mitigated = _business_profit(y_eval, approve_mitigated, credit_eval)
    acc_mitigated = accuracy_score(y_eval, reject_mitigated)

    # baseline recomputed on the SAME eval half for an apples-to-apples comparison
    approve_eval_baseline = proba_test[eval_mask] < threshold
    reject_eval_baseline = (~approve_eval_baseline).astype(int)
    profit_baseline_same_split = _business_profit(y_eval, approve_eval_baseline, credit_eval)
    acc_baseline_same_split = accuracy_score(y_eval, reject_eval_baseline)
    gm_base_same_split = _group_metrics(y_eval, reject_eval_baseline, region_eval)

    print(f"\nprofit/applicant  baseline={profit_baseline_same_split:.2f}   mitigated={profit_mitigated:.2f}   "
          f"delta={profit_mitigated - profit_baseline_same_split:+.2f}")
    print(f"accuracy          baseline={acc_baseline_same_split:.4f}   mitigated={acc_mitigated:.4f}   "
          f"delta={acc_mitigated - acc_baseline_same_split:+.4f}")

    fpr_gap_baseline = gm_base_same_split["fpr_reject_given_good"].max() - gm_base_same_split["fpr_reject_given_good"].min()
    fpr_gap_mitigated = gm_mit["fpr_reject_given_good"].max() - gm_mit["fpr_reject_given_good"].min()
    print(f"FPR gap across REGION_GROUP   baseline={fpr_gap_baseline:.4f}   mitigated={fpr_gap_mitigated:.4f}")

    report["mitigated"] = {
        "by_region": gm_mit.to_dict(orient="records"),
        "profit_per_applicant": profit_mitigated,
        "accuracy": acc_mitigated,
        "fpr_gap": fpr_gap_mitigated,
    }
    report["baseline_same_eval_split"] = {
        "by_region": gm_base_same_split.to_dict(orient="records"),
        "profit_per_applicant": profit_baseline_same_split,
        "accuracy": acc_baseline_same_split,
        "fpr_gap": fpr_gap_baseline,
    }

    print("\n" + "-" * 78)
    print("Accuracy-fairness trade-off, in one line:")
    print(f"  equalizing FPR across regions ({fpr_gap_baseline:.3f} -> {fpr_gap_mitigated:.3f} gap) cost "
          f"{profit_baseline_same_split - profit_mitigated:.2f} currency units of profit per applicant "
          f"and {acc_baseline_same_split - acc_mitigated:+.4f} accuracy.")
    print("  Whether that trade is acceptable is a policy decision, not a modelling one --")
    print("  and per-group thresholds are themselves legally fraught (see module docstring).")
    print("  A deployable alternative: drop/attenuate REGION_GROUP-correlated proxy features")
    print("  and monitor subgroup FPR in production rather than optimizing it directly.")

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLE_DIR / "fairness_audit.json", "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"\nWrote {TABLE_DIR / 'fairness_audit.json'}")


if __name__ == "__main__":
    main()
