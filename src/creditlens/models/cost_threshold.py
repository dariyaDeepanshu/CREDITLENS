"""Cost-sensitive decisioning: turns a calibrated default probability into an
approve/reject decision by maximising expected profit, not by thresholding
at 0.5.

Profit matrix, per applicant, scaled by their own requested credit amount
(so the optimal threshold doesn't depend on loan size -- see below):

                        no default (1-p)          default (p)
  approve            +NET_MARGIN_RATE * credit   -LGD_RATE * credit
  reject                        0                          0

NET_MARGIN_RATE = 0.06 -- net interest margin captured over the life of the
loan if it performs, after funding cost and opex. This is a simplification
(real margin depends on term, rate, prepayment) but a defensible order of
magnitude for unsecured consumer lending.

LGD_RATE = 0.45 -- loss given default as a fraction of exposure, a standard
Basel-style assumption for unsecured retail credit (typically 45% absent
collateral or recovery data).

Because both cells of the "approve" row scale linearly with the same
applicant's credit amount, the profit-maximising threshold has a closed
form that is *independent of loan size*:

    t* = NET_MARGIN_RATE / (NET_MARGIN_RATE + LGD_RATE)

With the assumptions above, t* = 0.06 / 0.51 ~= 0.1176 -- nowhere near 0.5,
because the asymmetry between what you gain from a good loan (a thin margin)
and what you lose on a bad one (nearly half the exposure) is large. This
script both sweeps the threshold empirically against realised test-set
outcomes (a backtest of the policy) and reports the closed-form optimum, so
the two can be checked against each other.

Run: python -m creditlens.models.cost_threshold
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from creditlens.data.loaders import load_raw
from creditlens.data.schema import TARGET
from creditlens.features.build_features import build_features

MODEL_DIR = Path("reports/models")
FIG_DIR = Path("reports/figures")
TABLE_DIR = Path("reports/tables")

NET_MARGIN_RATE = 0.06
LGD_RATE = 0.45
ANALYTIC_OPTIMAL_THRESHOLD = NET_MARGIN_RATE / (NET_MARGIN_RATE + LGD_RATE)


def profit_curve(y_true: np.ndarray, proba: np.ndarray, credit: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    margin_profit = NET_MARGIN_RATE * credit
    default_loss = LGD_RATE * credit
    per_applicant_profit_if_approved = np.where(y_true == 0, margin_profit, -default_loss)

    rows = []
    n = len(y_true)
    for t in thresholds:
        approve = proba < t
        total_profit = per_applicant_profit_if_approved[approve].sum()
        rows.append({
            "threshold": t,
            "approval_rate": approve.mean(),
            "expected_profit_per_applicant": total_profit / n,
            "realized_default_rate_among_approved": y_true[approve].mean() if approve.any() else np.nan,
        })
    return pd.DataFrame(rows)


def main() -> None:
    preds = pd.read_parquet(MODEL_DIR / "champion_test_predictions_calibrated.parquet")

    tables = load_raw()
    features = build_features(tables).to_pandas()
    preds = preds.merge(features[["SK_ID_CURR", "AMT_CREDIT"]], on="SK_ID_CURR", how="left")

    y_true = preds[TARGET].to_numpy()
    proba = preds["proba_calibrated"].to_numpy()
    credit = preds["AMT_CREDIT"].to_numpy()

    thresholds = np.linspace(0.0, 1.0, 201)
    curve = profit_curve(y_true, proba, credit, thresholds)

    best_row = curve.loc[curve["expected_profit_per_applicant"].idxmax()]
    naive_row = curve.iloc[(curve["threshold"] - 0.5).abs().idxmin()]
    base_rate_threshold = y_true.mean()
    base_rate_row = curve.iloc[(curve["threshold"] - base_rate_threshold).abs().idxmin()]

    uplift_vs_naive = best_row["expected_profit_per_applicant"] - naive_row["expected_profit_per_applicant"]

    result = {
        "net_margin_rate": NET_MARGIN_RATE,
        "lgd_rate": LGD_RATE,
        "analytic_optimal_threshold": ANALYTIC_OPTIMAL_THRESHOLD,
        "empirical_optimal_threshold": float(best_row["threshold"]),
        "empirical_optimal_expected_profit_per_applicant": float(best_row["expected_profit_per_applicant"]),
        "empirical_optimal_approval_rate": float(best_row["approval_rate"]),
        "naive_0.5_threshold_expected_profit_per_applicant": float(naive_row["expected_profit_per_applicant"]),
        "naive_0.5_threshold_approval_rate": float(naive_row["approval_rate"]),
        "base_rate_threshold_expected_profit_per_applicant": float(base_rate_row["expected_profit_per_applicant"]),
        "uplift_vs_naive_0.5_per_applicant": float(uplift_vs_naive),
    }
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLE_DIR / "cost_threshold.json", "w") as f:
        json.dump(result, f, indent=2)
    curve.to_csv(TABLE_DIR / "profit_curve.csv", index=False)

    print(f"analytic optimal threshold:   {ANALYTIC_OPTIMAL_THRESHOLD:.4f}")
    print(f"empirical optimal threshold:  {best_row['threshold']:.4f}  "
          f"(profit/applicant cu {best_row['expected_profit_per_applicant']:.2f}, "
          f"approval rate {best_row['approval_rate']:.1%})")
    print(f"naive t=0.5:                   profit/applicant cu {naive_row['expected_profit_per_applicant']:.2f}, "
          f"approval rate {naive_row['approval_rate']:.1%}")
    print(f"uplift (optimal vs naive 0.5): cu {uplift_vs_naive:.2f} per applicant")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(curve["threshold"], curve["expected_profit_per_applicant"], color="#2563eb")
    ax.axvline(best_row["threshold"], color="#16a34a", linestyle="--",
               label=f"profit-optimal t={best_row['threshold']:.3f}")
    ax.axvline(0.5, color="#dc2626", linestyle="--", label="naive t=0.5")
    ax.axvline(ANALYTIC_OPTIMAL_THRESHOLD, color="#16a34a", linestyle=":", alpha=0.6,
               label=f"closed-form t*={ANALYTIC_OPTIMAL_THRESHOLD:.3f}")
    ax.set_xlabel("approval threshold (approve if calibrated p(default) < t)")
    ax.set_ylabel("expected profit per applicant (currency units)")
    ax.set_title("Expected profit vs. decision threshold")
    ax.legend()
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "profit_vs_threshold.png", dpi=130)
    print(f"Wrote {FIG_DIR / 'profit_vs_threshold.png'}")


if __name__ == "__main__":
    main()
