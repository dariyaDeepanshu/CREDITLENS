"""Qini / uplift-curve evaluation for treatment-effect models, generalised to
a continuous outcome (here: 12-month incremental profit).

The uplift curve plots, as we target the top-scoring fraction phi of the
population, the estimated *incremental* outcome that targeting captures:

    incremental_value(phi) = ( mean(Y | treated, top-k) - mean(Y | control, top-k) ) * k

evaluated on a randomised holdout, so the treated/control means inside each
prefix are unbiased. A model that ranks treatment effect well pushes the
curve above the straight "random targeting" line from (0, 0) to
(1, ATE * N). The Qini coefficient is the area between the two, normalised
by the area an oracle (ranking on the true effect) would achieve.
"""
from __future__ import annotations

import numpy as np

_trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))


def uplift_curve(y: np.ndarray, treatment: np.ndarray, score: np.ndarray, n_points: int = 100):
    """Returns (fraction_targeted, incremental_value) with fraction_targeted
    from 0..1. incremental_value is in outcome units (total, not per-capita)."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(treatment).astype(bool)
    order = np.argsort(-np.asarray(score, dtype=float))
    y, t = y[order], t[order]
    n = len(y)

    cum_t = np.cumsum(np.where(t, y, 0.0))
    cum_c = np.cumsum(np.where(~t, y, 0.0))
    n_t = np.cumsum(t)
    n_c = np.cumsum(~t)

    ks = np.unique(np.clip((np.linspace(0, 1, n_points + 1) * n).astype(int), 1, n))
    fracs, vals = [0.0], [0.0]
    for k in ks:
        i = k - 1
        if n_t[i] == 0 or n_c[i] == 0:
            continue
        mean_t = cum_t[i] / n_t[i]
        mean_c = cum_c[i] / n_c[i]
        fracs.append(k / n)
        vals.append((mean_t - mean_c) * k)
    return np.array(fracs), np.array(vals)


def _area_over_random(fracs: np.ndarray, vals: np.ndarray) -> float:
    """Trapezoidal area between the uplift curve and the (0,0)->(1, endpoint)
    random-targeting line."""
    if len(fracs) < 2:
        return 0.0
    endpoint = vals[-1]
    random_line = fracs * endpoint
    return float(_trapezoid(vals - random_line, fracs))


def qini_coefficient(y: np.ndarray, treatment: np.ndarray, score: np.ndarray,
                     true_effect: np.ndarray | None = None) -> float:
    """Area between the model's uplift curve and random targeting. If
    `true_effect` is given (synthetic data), normalise by the oracle area so
    1.0 == "as good as ranking on the true treatment effect", 0.0 == random."""
    fracs, vals = uplift_curve(y, treatment, score)
    model_area = _area_over_random(fracs, vals)
    if true_effect is None:
        return model_area
    o_fracs, o_vals = uplift_curve(y, treatment, true_effect)
    oracle_area = _area_over_random(o_fracs, o_vals)
    return model_area / oracle_area if abs(oracle_area) > 1e-9 else float("nan")


def uplift_at_k(y: np.ndarray, treatment: np.ndarray, score: np.ndarray, k_frac: float) -> float:
    """Per-capita incremental outcome for the top `k_frac` by score."""
    fracs, vals = uplift_curve(y, treatment, score)
    idx = int(np.argmin(np.abs(fracs - k_frac)))
    n = len(np.asarray(y))
    return float(vals[idx] / max(fracs[idx] * n, 1))
