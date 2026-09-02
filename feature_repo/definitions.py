"""Feast feature repo definitions. Schema is derived programmatically from
creditlens.features.build_features() so the feature store can never drift
out of sync with the training-time feature pipeline -- the single most
common way "point-in-time correct" feature stores quietly stop being
point-in-time correct in practice.

`feast apply` (run from this directory) picks this file up automatically.
"""
from __future__ import annotations

from datetime import timedelta

import polars as pl
from feast import Entity, FeatureView, Field, FileSource
from feast.types import Bool, Float64, Int64, String

from creditlens.data.loaders import load_raw
from creditlens.features.build_features import build_features

applicant = Entity(name="SK_ID_CURR", join_keys=["SK_ID_CURR"])

source = FileSource(
    path="data/features.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)

_POLARS_TO_FEAST = {
    pl.Float64: Float64, pl.Float32: Float64,
    pl.Int64: Int64, pl.Int32: Int64, pl.Int8: Int64, pl.Int16: Int64,
    pl.Boolean: Bool,
    pl.Utf8: String,
    pl.Date: String,  # dates stored as ISO strings among the features (not APPLICATION_DATE itself)
}

_EXCLUDE = {
    "SK_ID_CURR", "APPLICATION_DATE", "event_timestamp", "created_timestamp",
    # operational / post-hoc columns (see creditlens.data.schema
    # DISALLOWED_MODEL_FEATURES) -- never served as decision-time features
    "HIST_APPROVED", "MONTHS_ON_BOOK", "DEFAULT_EVENT",
}


def _feature_schema() -> list[Field]:
    tables = load_raw()
    features = build_features(tables)
    fields = []
    for name, dtype in features.schema.items():
        if name in _EXCLUDE:
            continue
        feast_type = _POLARS_TO_FEAST.get(dtype, String)
        fields.append(Field(name=name, dtype=feast_type))
    return fields


applicant_features = FeatureView(
    name="applicant_features",
    entities=[applicant],
    ttl=timedelta(days=3650),
    schema=_feature_schema(),
    source=source,
)
