"""Shared evaluation metrics: ranking (AUC, PR-AUC, KS) and calibration
(Brier, ECE). Used identically by baselines, the champion model, and the
final eval report so numbers in docs/MODEL_CARD.md are never computed two
different ways in two different scripts."""
from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    return float(ks_2samp(y_score[y_true == 1], y_score[y_true == 0]).statistic)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_idx = np.clip(np.digitize(y_prob, bin_edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_idx == b
        if not mask.any():
            continue
        conf = y_prob[mask].mean()
        acc = y_true[mask].mean()
        ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def reliability_curve(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    """Returns (bin_mean_predicted, bin_mean_observed, bin_counts) for plotting."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_idx = np.clip(np.digitize(y_prob, bin_edges[1:-1]), 0, n_bins - 1)
    mean_pred, mean_obs, counts = [], [], []
    for b in range(n_bins):
        mask = bin_idx == b
        if not mask.any():
            mean_pred.append(np.nan)
            mean_obs.append(np.nan)
            counts.append(0)
            continue
        mean_pred.append(y_prob[mask].mean())
        mean_obs.append(y_true[mask].mean())
        counts.append(int(mask.sum()))
    return np.array(mean_pred), np.array(mean_obs), np.array(counts)


def compute_metrics(y_true, y_prob) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "ks": ks_statistic(y_true, y_prob),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
    }
