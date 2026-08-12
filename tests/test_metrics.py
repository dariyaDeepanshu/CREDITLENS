"""Correctness checks for creditlens.eval.metrics -- these back every
number in docs/MODEL_CARD.md, so a silent regression here would be worse
than one almost anywhere else in the codebase."""
from __future__ import annotations

import numpy as np

from creditlens.eval.metrics import compute_metrics, expected_calibration_error, ks_statistic


def test_perfect_ranking_gives_auc_one():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_score = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    m = compute_metrics(y_true, y_score)
    assert m["auc"] == 1.0


def test_random_ranking_gives_auc_near_half():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=5000)
    y_score = rng.random(5000)
    m = compute_metrics(y_true, y_score)
    assert 0.45 < m["auc"] < 0.55


def test_perfectly_calibrated_scores_give_zero_ece():
    rng = np.random.default_rng(0)
    n = 20000
    y_prob = np.tile(np.linspace(0.05, 0.95, 10), n // 10)
    y_true = (rng.random(n) < y_prob).astype(int)
    ece = expected_calibration_error(y_true, y_prob, n_bins=10)
    assert ece < 0.02


def test_badly_miscalibrated_scores_give_high_ece():
    y_true = np.zeros(1000, dtype=int)
    y_prob = np.full(1000, 0.9)
    ece = expected_calibration_error(y_true, y_prob, n_bins=10)
    assert ece > 0.8


def test_ks_statistic_zero_for_identical_distributions():
    rng = np.random.default_rng(0)
    scores = rng.random(2000)
    y_true = rng.integers(0, 2, size=2000)
    # shuffle so class assignment is independent of score -> distributions
    # of scores within each class should be near-identical
    ks = ks_statistic(y_true, scores)
    assert ks < 0.1


def test_ks_statistic_high_for_separated_distributions():
    y_true = np.array([0] * 500 + [1] * 500)
    y_score = np.concatenate([np.full(500, 0.1), np.full(500, 0.9)])
    ks = ks_statistic(y_true, y_score)
    assert ks == 1.0
