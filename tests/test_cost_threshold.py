"""Correctness checks for the profit-curve sweep: approval rate must be
monotonic in the threshold, the endpoints must behave as expected, and the
closed-form optimal threshold must actually be a local optimum of the swept
curve (otherwise the two would disagree in docs/MODEL_CARD.md, which is
exactly the kind of thing that should fail loudly)."""
from __future__ import annotations

import numpy as np

from creditlens.models.cost_threshold import ANALYTIC_OPTIMAL_THRESHOLD, profit_curve


def _synthetic_backtest(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    proba = rng.random(n)
    y_true = (rng.random(n) < proba).astype(int)  # proba is well-calibrated by construction
    credit = np.full(n, 100_000.0)  # flat credit amount -> isolates the threshold math
    return y_true, proba, credit


def test_approval_rate_is_monotonic_nonincreasing_in_threshold_complement():
    # approve if proba < t, so approval rate is monotonic *non-decreasing* in t
    y_true, proba, credit = _synthetic_backtest()
    thresholds = np.linspace(0, 1, 21)
    curve = profit_curve(y_true, proba, credit, thresholds)
    diffs = np.diff(curve["approval_rate"].to_numpy())
    assert (diffs >= -1e-9).all()


def test_threshold_zero_approves_nobody():
    y_true, proba, credit = _synthetic_backtest()
    curve = profit_curve(y_true, proba, credit, np.array([0.0]))
    assert curve.iloc[0]["approval_rate"] == 0.0
    assert curve.iloc[0]["expected_profit_per_applicant"] == 0.0


def test_threshold_one_approves_everybody():
    y_true, proba, credit = _synthetic_backtest()
    curve = profit_curve(y_true, proba, credit, np.array([1.0 + 1e-9]))
    assert curve.iloc[0]["approval_rate"] == 1.0


def test_closed_form_threshold_near_empirical_optimum_on_well_calibrated_data():
    # with well-calibrated probabilities and a flat credit amount, the swept
    # optimum should land close to the closed-form t* -- this is the same
    # sanity check the model card leans on to cross-validate the two.
    y_true, proba, credit = _synthetic_backtest(n=200_000)
    thresholds = np.linspace(0.0, 0.4, 401)
    curve = profit_curve(y_true, proba, credit, thresholds)
    empirical_best = curve.loc[curve["expected_profit_per_applicant"].idxmax(), "threshold"]
    assert abs(empirical_best - ANALYTIC_OPTIMAL_THRESHOLD) < 0.02
