"""Reject inference: the historical accept/reject flag must never reach the
model, and the synthetic selection bias it encodes must be real (rejects
enriched for default) -- otherwise the whole exercise is testing nothing."""
from __future__ import annotations

import polars as pl
import pytest

from creditlens.data.loaders import load_raw
from creditlens.data.schema import TARGET
from creditlens.eval.reject_inference import _gap_closed
from creditlens.features.build_features import build_features
from creditlens.models.feature_list import get_model_feature_columns, get_numeric_feature_columns


@pytest.fixture(scope="module")
def tables():
    return load_raw(n_train_pool=4000, n_prod=500, seed=11, force_regen=True)


@pytest.fixture(scope="module")
def features(tables):
    return build_features(tables)


def test_hist_approved_present_but_never_a_model_feature(features):
    assert "HIST_APPROVED" in features.columns
    assert "HIST_APPROVED" not in get_model_feature_columns(features)
    assert "HIST_APPROVED" not in get_numeric_feature_columns(features)


def test_selection_bias_is_real(tables):
    app = tables["application"]
    approved = app.filter(pl.col("HIST_APPROVED"))[TARGET].mean()
    rejected = app.filter(~pl.col("HIST_APPROVED"))[TARGET].mean()
    assert 0.0 < approved < rejected, (approved, rejected)
    assert rejected / approved > 1.3  # a materially worse reject population


def test_incumbent_approval_rate_is_about_70pct(tables):
    rate = tables["application"]["HIST_APPROVED"].mean()
    assert 0.6 < rate < 0.8


def test_gap_closed_semantics():
    # method reaches the oracle -> 1.0; stays at accept-only -> 0.0; worse -> negative
    assert _gap_closed(0.70, 0.80, 0.80) == pytest.approx(1.0)
    assert _gap_closed(0.70, 0.70, 0.80) == pytest.approx(0.0)
    assert _gap_closed(0.70, 0.65, 0.80) < 0
