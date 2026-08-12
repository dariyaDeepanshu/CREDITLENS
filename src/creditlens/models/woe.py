"""Weight-of-Evidence binning + logistic regression -- the credit-scorecard
technique banks actually use, included as baseline (c) precisely so the
champion model has to beat a real industry method, not just a straw man.

WoE for bin b: ln( (fraction of goods in b) / (fraction of bads in b) ).
A monotutonically-binned, WoE-encoded logistic regression is exactly what a
traditional scorecard is: interpretable per-bin points, no black box.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class WoEEncoder:
    def __init__(self, n_bins: int = 10, smoothing: float = 0.5):
        self.n_bins = n_bins
        self.smoothing = smoothing
        self.bin_edges_: dict[str, np.ndarray] = {}
        self.woe_maps_: dict[str, np.ndarray] = {}
        self.iv_: dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WoEEncoder":
        y = np.asarray(y)
        n_good = (y == 0).sum()
        n_bad = (y == 1).sum()
        for col in X.columns:
            x = X[col].to_numpy(dtype=float)
            finite = x[np.isfinite(x)]
            if len(np.unique(finite)) < 2:
                edges = np.array([-np.inf, np.inf])
            else:
                quantiles = np.linspace(0, 1, self.n_bins + 1)
                edges = np.unique(np.quantile(finite, quantiles))
                edges[0] = -np.inf
                edges[-1] = np.inf
                if len(edges) < 2:
                    edges = np.array([-np.inf, np.inf])
            bin_idx = np.digitize(np.nan_to_num(x, nan=np.nanmedian(finite) if len(finite) else 0.0), edges[1:-1])
            n_actual_bins = len(edges) - 1
            woe = np.zeros(n_actual_bins)
            iv = 0.0
            for b in range(n_actual_bins):
                mask = bin_idx == b
                good = (y[mask] == 0).sum() + self.smoothing
                bad = (y[mask] == 1).sum() + self.smoothing
                dist_good = good / (n_good + self.smoothing * n_actual_bins)
                dist_bad = bad / (n_bad + self.smoothing * n_actual_bins)
                w = np.log(dist_good / dist_bad)
                woe[b] = w
                iv += (dist_good - dist_bad) * w
            self.bin_edges_[col] = edges
            self.woe_maps_[col] = woe
            self.iv_[col] = float(iv)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col in X.columns:
            x = X[col].to_numpy(dtype=float)
            edges = self.bin_edges_[col]
            finite = x[np.isfinite(x)]
            fill = np.nanmedian(finite) if len(finite) else 0.0
            bin_idx = np.digitize(np.nan_to_num(x, nan=fill), edges[1:-1])
            bin_idx = np.clip(bin_idx, 0, len(self.woe_maps_[col]) - 1)
            out[col] = self.woe_maps_[col][bin_idx]
        return pd.DataFrame(out, index=X.index)

    def information_value_table(self) -> pd.DataFrame:
        return pd.DataFrame({"feature": list(self.iv_), "information_value": list(self.iv_.values())}) \
            .sort_values("information_value", ascending=False).reset_index(drop=True)
