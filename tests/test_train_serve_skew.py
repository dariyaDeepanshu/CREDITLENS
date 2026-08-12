"""Proves training-time and serving-time feature retrieval are identical.

This is the check most portfolio projects skip: it's easy to have a
`build_features()` used for training and a *separately hand-written* feature
computation living in the API for serving, and have them silently drift
apart. Here there is exactly one feature computation
(creditlens.features.build_features), and this test verifies that Feast's
point-in-time historical retrieval (what would back a re-training run) and
its online-store retrieval (what the live API uses, see
creditlens.api.main) both reproduce it exactly for a sample of real
applicants.

Requires `python -m creditlens.features.feast_setup` to have been run first
(materializes feature_repo/data/online_store.db) -- skipped otherwise so a
plain `pytest` on a fresh checkout doesn't fail for an environment reason.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import polars as pl
import pytest

from creditlens.data.loaders import load_raw
from creditlens.features.build_features import build_features

REPO_DIR = Path("feature_repo")

pytestmark = pytest.mark.skipif(
    not (REPO_DIR / "data" / "online_store.db").exists(),
    reason="feature store not materialized; run `python -m creditlens.features.feast_setup` first",
)


@pytest.fixture(scope="module")
def ground_truth() -> pl.DataFrame:
    tables = load_raw()
    return build_features(tables)


@pytest.fixture(scope="module")
def store():
    from feast import FeatureStore
    return FeatureStore(repo_path=str(REPO_DIR))


@pytest.fixture(scope="module")
def sample_ids(ground_truth) -> list[int]:
    return ground_truth["SK_ID_CURR"].sample(n=200, seed=7).to_list()


CHECK_COLS = ["AMT_INCOME_TOTAL", "dti_ratio", "ext_source_mean", "bureau_n_credits_total",
              "bureau_dpd_rate_12m", "inst_late_rate_12m", "cc_avg_utilization", "is_unemployed_or_pensioner"]


def test_historical_retrieval_matches_build_features(store, ground_truth, sample_ids):
    gt = ground_truth.filter(pl.col("SK_ID_CURR").is_in(sample_ids)).to_pandas().set_index("SK_ID_CURR")

    entity_df = pd.DataFrame({
        "SK_ID_CURR": sample_ids,
        "event_timestamp": pd.to_datetime(gt.loc[sample_ids, "APPLICATION_DATE"]).to_numpy(),
    })
    feature_refs = [f"applicant_features:{c}" for c in CHECK_COLS]
    served = store.get_historical_features(entity_df=entity_df, features=feature_refs).to_df()
    served = served.set_index("SK_ID_CURR")

    for col in CHECK_COLS:
        expected = gt.loc[served.index, col]
        actual = served[col]
        if pd.api.types.is_float_dtype(expected):
            assert (expected - actual).abs().max() < 1e-6, f"{col} mismatch between build_features and Feast historical retrieval"
        else:
            mismatches = (expected.astype(str) != actual.astype(str)).sum()
            assert mismatches == 0, f"{col} mismatch between build_features and Feast historical retrieval"


def test_online_retrieval_matches_build_features(store, ground_truth, sample_ids):
    gt = ground_truth.filter(pl.col("SK_ID_CURR").is_in(sample_ids)).to_pandas().set_index("SK_ID_CURR")

    feature_refs = [f"applicant_features:{c}" for c in CHECK_COLS]
    online = store.get_online_features(
        features=feature_refs,
        entity_rows=[{"SK_ID_CURR": i} for i in sample_ids],
    ).to_df().set_index("SK_ID_CURR")

    for col in CHECK_COLS:
        expected = gt.loc[online.index, col]
        actual = online[col]
        if pd.api.types.is_float_dtype(expected):
            assert (expected - actual).abs().max() < 1e-6, f"{col} mismatch between build_features and Feast online retrieval"
        else:
            mismatches = (expected.astype(str) != actual.astype(str)).sum()
            assert mismatches == 0, f"{col} mismatch between build_features and Feast online retrieval"
