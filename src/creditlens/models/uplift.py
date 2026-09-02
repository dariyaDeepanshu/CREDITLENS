"""Uplift modelling for credit-limit increases: who should be *offered* a
limit increase, given that the goal is incremental profit, not "who will be
profitable after we give them one".

Trains three standard meta-learners on the randomised portfolio
(creditlens.data.synth_uplift) and evaluates them on a held-out slice with
Qini curves and a head-to-head of targeting policies. Because the data is
synthetic every customer's true treatment effect is known, so we can also
report an oracle ceiling and how well each model recovers the true CATE.

  S-learner  -- one regressor with treatment as a feature; CATE = f(x, 1) - f(x, 0)
  T-learner  -- separate treated / control regressors; CATE = mu1(x) - mu0(x)
  X-learner  -- T-learner + a second stage that regresses imputed effects,
                combined via the propensity (0.5 here -- it's an RCT)

Run: python -m creditlens.models.uplift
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
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

from creditlens.data.synth_uplift import (
    OUTCOME_COL,
    TREATMENT_COL,
    TRUE_CATE_COL,
    UPLIFT_COVARIATES,
    load_uplift,
)
from creditlens.eval.uplift_metrics import qini_coefficient, uplift_curve

FIG_DIR = Path("reports/figures")
TABLE_DIR = Path("reports/tables")

_REG = dict(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8,
            colsample_bytree=0.8, verbosity=-1, random_state=42)


def _reg() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(**_REG)


def s_learner(Xtr, ttr, ytr, Xte):
    m = _reg().fit(pd.concat([Xtr, ttr.rename("T")], axis=1), ytr)
    x1 = Xte.assign(T=1)
    x0 = Xte.assign(T=0)
    return m.predict(x1) - m.predict(x0)


def t_learner(Xtr, ttr, ytr, Xte):
    m1 = _reg().fit(Xtr[ttr == 1], ytr[ttr == 1])
    m0 = _reg().fit(Xtr[ttr == 0], ytr[ttr == 0])
    return m1.predict(Xte) - m0.predict(Xte), m1, m0


def x_learner(Xtr, ttr, ytr, Xte, m1, m0):
    # stage 2: impute individual effects within each arm, regress on X
    d1 = ytr[ttr == 1] - m0.predict(Xtr[ttr == 1])
    d0 = m1.predict(Xtr[ttr == 0]) - ytr[ttr == 0]
    tau1 = _reg().fit(Xtr[ttr == 1], d1).predict(Xte)
    tau0 = _reg().fit(Xtr[ttr == 0], d0).predict(Xte)
    return 0.5 * tau1 + 0.5 * tau0  # propensity = 0.5 (RCT)


def _policy_incremental_per_1000(y, t, credit_targeted_mask, n_total) -> float:
    """Unbiased incremental profit (vs running no programme) from targeting
    the masked subset, scaled to per-1,000 customers."""
    m = np.asarray(credit_targeted_mask, dtype=bool)
    if m.sum() == 0:
        return 0.0
    yt, tt = y[m], t[m]
    if (tt == 1).sum() == 0 or (tt == 0).sum() == 0:
        return float("nan")
    effect = yt[tt == 1].mean() - yt[tt == 0].mean()
    return float(effect * m.sum() / n_total * 1000)


def main() -> None:
    df = load_uplift().to_pandas()
    train_df, test_df = train_test_split(df, test_size=0.3, random_state=42, shuffle=True)

    Xtr = train_df[UPLIFT_COVARIATES].reset_index(drop=True)
    ttr = train_df[TREATMENT_COL].reset_index(drop=True)
    ytr = train_df[OUTCOME_COL].reset_index(drop=True)
    Xte = test_df[UPLIFT_COVARIATES].reset_index(drop=True)
    yte = test_df[OUTCOME_COL].to_numpy()
    tte = test_df[TREATMENT_COL].to_numpy()
    true_cate_te = test_df[TRUE_CATE_COL].to_numpy()
    n_te = len(test_df)

    ate = yte[tte == 1].mean() - yte[tte == 0].mean()
    print(f"portfolio: {len(df):,} customers, {df[TREATMENT_COL].mean():.1%} treated (RCT)")
    print(f"average treatment effect (holdout): {ate:+.1f} profit/customer "
          f"-- a blanket limit-increase programme is {'marginal' if abs(ate) < 20 else 'clearly ' + ('profitable' if ate > 0 else 'loss-making')}")

    cate = {}
    cate["s_learner"] = s_learner(Xtr, ttr, ytr, Xte)
    cate["t_learner"], m1, m0 = t_learner(Xtr, ttr, ytr, Xte)
    cate["x_learner"] = x_learner(Xtr, ttr, ytr, Xte, m1, m0)
    cate["oracle"] = true_cate_te

    # a response model for contrast: predict post-treatment profit, target the
    # most profitable -- ignores whether the profit is *caused* by the offer
    response_model = _reg().fit(Xtr[ttr == 1], ytr[ttr == 1])
    response_score = response_model.predict(Xte)

    report: dict = {"ate_holdout": float(ate), "n_test": n_te, "qini": {}, "cate_recovery": {}, "policy_incremental_per_1000": {}}

    print("\n-- Qini coefficient (1.0 = oracle ranking, 0.0 = random) --")
    for name in ("s_learner", "t_learner", "x_learner"):
        q = qini_coefficient(yte, tte, cate[name], true_effect=true_cate_te)
        rho = spearmanr(cate[name], true_cate_te).statistic
        report["qini"][name] = float(q)
        report["cate_recovery"][name] = {"spearman_vs_true_cate": float(rho)}
        print(f"  {name:10s} Qini={q:.3f}   Spearman(pred, true CATE)={rho:.3f}")
    q_response = qini_coefficient(yte, tte, response_score, true_effect=true_cate_te)
    report["qini"]["response_model"] = float(q_response)
    print(f"  {'response':10s} Qini={q_response:.3f}   (targets profitable customers, not persuadable ones)")

    # ---- targeting-policy head-to-head ----------------------------------
    best = max(("s_learner", "t_learner", "x_learner"), key=lambda k: report["qini"][k])
    policies = {
        "treat_all": np.ones(n_te, bool),
        "treat_none": np.zeros(n_te, bool),
        "response_model_top50pct": response_score >= np.median(response_score),
        f"uplift_{best}_positive": cate[best] > 0,
        "oracle_positive_true_cate": true_cate_te > 0,
    }
    print(f"\n-- incremental profit per 1,000 customers, by targeting policy (best uplift learner: {best}) --")
    for name, mask in policies.items():
        v = _policy_incremental_per_1000(yte, tte, mask, n_te)
        report["policy_incremental_per_1000"][name] = v
        print(f"  {name:28s} {v:+8.0f}   (targets {mask.mean():.0%})")

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLE_DIR / "uplift.json", "w") as f:
        json.dump(report, f, indent=2)

    # ---- figures ------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name, color in [("t_learner", "#2563eb"), ("s_learner", "#0891b2"),
                        ("x_learner", "#7c3aed"), ("oracle", "#16a34a")]:
        fr, val = uplift_curve(yte, tte, cate[name])
        ax.plot(fr, val / 1000, "-", color=color, label=name)
    fr, val = uplift_curve(yte, tte, response_score)
    ax.plot(fr, val / 1000, "--", color="#dc2626", label="response model")
    ax.plot([0, 1], [0, val[-1] / 1000], "k:", alpha=0.5, label="random targeting")
    ax.set_xlabel("fraction of portfolio targeted (highest predicted uplift first)")
    ax.set_ylabel("cumulative incremental profit (thousands)")
    ax.set_title("Uplift curves: limit-increase targeting")
    ax.legend()
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "uplift_qini.png", dpi=130)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(true_cate_te, cate[best], s=6, alpha=0.25, color="#2563eb")
    lim = np.percentile(np.abs(true_cate_te), 99)
    ax.plot([-lim, lim], [-lim, lim], "k--", alpha=0.5)
    ax.axhline(0, color="#888", lw=0.8)
    ax.axvline(0, color="#888", lw=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("true CATE (incremental profit)")
    ax.set_ylabel(f"predicted CATE ({best})")
    ax.set_title("Recovered treatment effect vs. truth")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "uplift_cate_calibration.png", dpi=130)

    print(f"\nWrote {TABLE_DIR / 'uplift.json'}, {FIG_DIR / 'uplift_qini.png'}, "
          f"{FIG_DIR / 'uplift_cate_calibration.png'}")


if __name__ == "__main__":
    main()
