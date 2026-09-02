"""Synthetic randomised-experiment portfolio for the credit-limit-increase
uplift analysis (docs/UPLIFT.md).

This is a *separate* dataset from the application dataset -- limit increases
are an existing-customer decision, not an origination decision -- with its
own cache under data/raw/uplift/. Every customer has both potential outcomes
generated (profit under "offered a limit increase" and under "not offered"),
and the treatment is assigned by a fair coin, so the true conditional
average treatment effect (CATE) is known and the observed outcome is just
the potential outcome matching the assigned arm.

The generative design puts customers in the four uplift quadrants:
  - persuadables   -- high responsiveness, low fragility: the increase drives
                      incremental spend/interest with little extra loss.
  - sure things     -- would stay profitable either way; the offer barely
                      moves them (wasted capital / risk headroom).
  - lost causes     -- unprofitable either way; the offer does nothing.
  - sleeping dogs   -- high fragility: the extra headroom pushes them into
                      overextension and the incremental loss outweighs the
                      incremental revenue (a NEGATIVE treatment effect).
A response model that targets "who will be profitable after the offer" walks
straight into the sleeping dogs; an uplift model that targets "who profits
*because of* the offer" does not. That contrast is the whole point.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

UPLIFT_DIR = Path("data/raw/uplift")

# the single source of truth for "what the uplift learners are allowed to
# see" -- everything else in the frame is treatment, outcome, or latent
UPLIFT_COVARIATES = [
    "current_limit",
    "utilization",
    "revolving_balance",
    "tenure_months",
    "prior_dpd_12m",
    "income_band",
    "months_since_limit_change",
]
TREATMENT_COL = "offered_increase"
OUTCOME_COL = "observed_profit_12m"
TRUE_CATE_COL = "_true_cate"

RNG_DEFAULT_SEED = 42


def _generate(n: int, rng: np.random.Generator) -> pl.DataFrame:
    tenure = rng.integers(6, 120, size=n)
    income_band = rng.integers(1, 6, size=n)          # 1 (low) .. 5 (high)
    current_limit = np.round(np.exp(rng.normal(8.6, 0.5, size=n)) * (0.7 + 0.15 * income_band), -2)
    utilization = np.clip(rng.beta(2.0, 3.0, size=n) + 0.05 * rng.normal(size=n), 0.01, 1.2)
    revolving_balance = np.round(current_limit * np.clip(utilization, 0, 1), -1)
    prior_dpd_12m = rng.poisson(0.35 + 0.4 * utilization, size=n).clip(0, 12)
    months_since_limit_change = rng.integers(3, 48, size=n)

    # latent drivers, never exposed to the learners
    responsiveness = np.clip(
        0.55 * (utilization) + 0.12 * (income_band - 3) + 0.30 * rng.normal(size=n), -1, 2,
    )
    fragility = np.clip(
        0.6 * utilization + 0.18 * prior_dpd_12m + 0.25 * rng.normal(size=n) - 0.05 * (income_band - 3),
        0, 3,
    )

    # randomised treatment: fair coin, no confounding
    offered = rng.integers(0, 2, size=n)

    headroom = np.clip(1.0 - utilization, 0.0, 1.0)
    limit_bump = 0.20 * current_limit  # the increase on offer, if taken up

    # baseline 12-month contribution if NOT offered an increase
    base_profit = (
        0.045 * revolving_balance
        + 30 * income_band
        - 0.9 * prior_dpd_12m * 40
        - 0.02 * current_limit * (utilization > 0.9)
        + rng.normal(0, 120, size=n)
    )

    # incremental revenue from the extra headroom being used (scales with
    # responsiveness and available headroom)
    incremental_revenue = 0.11 * limit_bump * np.clip(responsiveness, 0, None) * (0.4 + headroom)
    # incremental loss from overextension (scales with fragility)
    incremental_loss = 0.11 * limit_bump * fragility * (0.3 + utilization)
    true_cate = incremental_revenue - incremental_loss + rng.normal(0, 35, size=n)

    profit_control = base_profit
    profit_treat = base_profit + true_cate
    observed = np.where(offered == 1, profit_treat, profit_control)

    return pl.DataFrame({
        "CUST_ID": np.arange(1_000_000, 1_000_000 + n, dtype=np.int64),
        "current_limit": current_limit,
        "utilization": utilization.round(4),
        "revolving_balance": revolving_balance,
        "tenure_months": tenure.astype(np.int64),
        "prior_dpd_12m": prior_dpd_12m.astype(np.int64),
        "income_band": income_band.astype(np.int64),
        "months_since_limit_change": months_since_limit_change.astype(np.int64),
        TREATMENT_COL: offered.astype(np.int64),
        OUTCOME_COL: observed.round(2),
        "_profit_if_treated": profit_treat.round(2),
        "_profit_if_control": profit_control.round(2),
        TRUE_CATE_COL: true_cate.round(2),
    })


def load_uplift(n: int = 30_000, seed: int = RNG_DEFAULT_SEED, force_regen: bool = False) -> pl.DataFrame:
    UPLIFT_DIR.mkdir(parents=True, exist_ok=True)
    # cache keyed by (n, seed) so an ad-hoc call (a test, a notebook) with a
    # different size can never overwrite the default portfolio the pipeline
    # uses -- the same cache-clobbering trap documented in
    # creditlens.data.loaders and docs/MODEL_CARD.md's WoE correction.
    path = UPLIFT_DIR / f"portfolio_n{n}_s{seed}.parquet"
    if path.exists() and not force_regen:
        return pl.read_parquet(path)
    df = _generate(n, np.random.default_rng(seed))
    df.write_parquet(path)
    return df


if __name__ == "__main__":
    df = load_uplift(force_regen=True)
    print(f"rows={df.height}  treated share={df[TREATMENT_COL].mean():.3f}")
    print(f"mean observed profit: control={df.filter(pl.col(TREATMENT_COL) == 0)[OUTCOME_COL].mean():.1f}  "
          f"treated={df.filter(pl.col(TREATMENT_COL) == 1)[OUTCOME_COL].mean():.1f}")
    print(f"mean true CATE={df[TRUE_CATE_COL].mean():.1f}  "
          f"share positive={float((df[TRUE_CATE_COL] > 0).mean()):.3f}")
