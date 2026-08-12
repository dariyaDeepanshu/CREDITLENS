"""Mechanical enforcement of docs/LEAKAGE.md: disallowed columns must never
reach a model, and every relative-time column consumed by feature
aggregation must be point-in-time correct (<= 0)."""
from __future__ import annotations

import polars as pl
import pytest

from creditlens.data.loaders import load_raw
from creditlens.data.schema import DISALLOWED_MODEL_FEATURES
from creditlens.features.build_features import _assert_past_only, build_features
from creditlens.models.feature_list import get_model_feature_columns


@pytest.fixture(scope="module")
def tables():
    return load_raw(n_train_pool=2000, n_prod=500, seed=7, force_regen=True)


@pytest.fixture(scope="module")
def features(tables):
    return build_features(tables)


def test_disallowed_columns_never_selected_as_model_features(features):
    selected = get_model_feature_columns(features)
    leaked = set(selected) & set(DISALLOWED_MODEL_FEATURES)
    assert not leaked, f"disallowed columns reached the model feature set: {leaked}"


def test_point_in_time_bug_is_filtered_by_default(tables):
    # enforce_point_in_time=True (the default) must not raise, and the
    # underlying instalments join must contain no future-dated rows.
    build_features(tables, enforce_point_in_time=True)


def test_point_in_time_guard_detects_future_dates():
    df = pl.DataFrame({"SK_ID_CURR": [1, 2], "DAYS_CREDIT": [-10, 5]})
    with pytest.raises(ValueError, match="Point-in-time violation"):
        _assert_past_only(df, "DAYS_CREDIT", "bureau")


def test_point_in_time_guard_passes_clean_data():
    df = pl.DataFrame({"SK_ID_CURR": [1, 2], "DAYS_CREDIT": [-10, -5]})
    _assert_past_only(df, "DAYS_CREDIT", "bureau")  # should not raise


def test_target_leak_columns_present_in_raw_but_excluded_from_features(features):
    assert "LEAKY_TOTAL_PAID_AFTER_DECISION" in features.columns
    selected = get_model_feature_columns(features)
    assert "LEAKY_TOTAL_PAID_AFTER_DECISION" not in selected
    assert "LEAKY_FINAL_LOAN_STATUS" not in selected
