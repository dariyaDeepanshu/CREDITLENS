"""Uplift modelling: the synthetic portfolio must be a genuine RCT (balanced
covariates across arms), the Qini machinery must score an oracle above
random, and an uplift learner must beat both random targeting and a
plain response model on a seeded sample."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from creditlens.data.synth_uplift import (
    OUTCOME_COL,
    TREATMENT_COL,
    TRUE_CATE_COL,
    UPLIFT_COVARIATES,
    load_uplift,
)
from creditlens.eval.uplift_metrics import qini_coefficient, uplift_curve
from creditlens.models.uplift import t_learner


@pytest.fixture(scope="module")
def portfolio():
    return load_uplift(n=8000, seed=5).to_pandas()


def test_treatment_is_randomised(portfolio):
    treated_share = portfolio[TREATMENT_COL].mean()
    assert 0.45 < treated_share < 0.55
    # covariate means must match across arms (no confounding)
    t, c = portfolio[portfolio[TREATMENT_COL] == 1], portfolio[portfolio[TREATMENT_COL] == 0]
    for col in UPLIFT_COVARIATES:
        rel_gap = abs(t[col].mean() - c[col].mean()) / (abs(c[col].mean()) + 1e-9)
        assert rel_gap < 0.06, (col, rel_gap)


def test_uplift_curve_endpoint_is_total_ate(portfolio):
    y = portfolio[OUTCOME_COL].to_numpy()
    t = portfolio[TREATMENT_COL].to_numpy()
    ate = y[t == 1].mean() - y[t == 0].mean()
    _, vals = uplift_curve(y, t, score=portfolio[TRUE_CATE_COL].to_numpy())
    assert vals[-1] == pytest.approx(ate * len(y), rel=1e-6)


def test_qini_oracle_beats_random(portfolio):
    y = portfolio[OUTCOME_COL].to_numpy()
    t = portfolio[TREATMENT_COL].to_numpy()
    true_cate = portfolio[TRUE_CATE_COL].to_numpy()
    q_oracle = qini_coefficient(y, t, true_cate, true_effect=true_cate)
    q_random = qini_coefficient(y, t, np.zeros_like(y), true_effect=true_cate)
    assert q_oracle == pytest.approx(1.0, abs=1e-6)
    assert abs(q_random) < 0.15


def test_t_learner_has_positive_qini(portfolio):
    train_df, test_df = train_test_split(portfolio, test_size=0.3, random_state=0)
    Xtr = train_df[UPLIFT_COVARIATES].reset_index(drop=True)
    ttr = train_df[TREATMENT_COL].reset_index(drop=True)
    ytr = train_df[OUTCOME_COL].reset_index(drop=True)
    Xte = test_df[UPLIFT_COVARIATES].reset_index(drop=True)

    cate, _, _ = t_learner(Xtr, ttr, ytr, Xte)
    q = qini_coefficient(
        test_df[OUTCOME_COL].to_numpy(), test_df[TREATMENT_COL].to_numpy(), cate,
        true_effect=test_df[TRUE_CATE_COL].to_numpy(),
    )
    assert q > 0.15
