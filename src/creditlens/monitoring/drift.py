"""PSI/KS drift statistics. Textbook thresholds (used throughout the
monitoring simulation): PSI < 0.1 no material shift, 0.1-0.25 moderate,
>= 0.25 significant -- these are the standard credit-risk-industry cutoffs,
not something invented for this project.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp

PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25


def psi_numeric(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if len(reference) == 0 or len(current) == 0:
        return 0.0
    edges = np.quantile(reference, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(edges)
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), 1e-4, None)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), 1e-4, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_categorical(reference: np.ndarray, current: np.ndarray) -> float:
    categories = sorted(set(reference) | set(current))
    ref_pct = np.array([np.mean(reference == c) for c in categories])
    cur_pct = np.array([np.mean(current == c) for c in categories])
    ref_pct = np.clip(ref_pct, 1e-4, None)
    cur_pct = np.clip(cur_pct, 1e-4, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def ks_drift(reference: np.ndarray, current: np.ndarray) -> float:
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if len(reference) == 0 or len(current) == 0:
        return 0.0
    return float(ks_2samp(reference, current).statistic)


def psi_severity(psi: float) -> str:
    if psi >= PSI_SIGNIFICANT:
        return "significant"
    if psi >= PSI_MODERATE:
        return "moderate"
    return "none"
