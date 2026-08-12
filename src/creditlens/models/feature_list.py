"""Single source of truth for "what is a model feature". Used by training,
serving, and tests/test_leakage.py, so there is exactly one place that can
get the allow/deny decision wrong -- and it's covered by a test.
"""
from __future__ import annotations

import polars as pl

from creditlens.data.schema import DISALLOWED_MODEL_FEATURES

# categorical columns the model is allowed to see, handled as native
# categoricals by LightGBM/CatBoost rather than one-hot encoded
CATEGORICAL_FEATURES = [
    "NAME_CONTRACT_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_EDUCATION_TYPE",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
]

# the 8 hand-picked features for the interpretable logistic baseline
# (docs/LEAKAGE.md-clean, static application fields only -- no engineered
# behavioural aggregates, that's the point of it being a baseline)
BASELINE_8_FEATURES = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "dti_ratio",
    "credit_income_ratio",
    "ext_source_mean",
    "years_employed",
    "is_unemployed_or_pensioner",
    "age_years",
]


def get_model_feature_columns(features: pl.DataFrame) -> list[str]:
    """All columns eligible for the champion model: everything except
    disallowed (leakage/protected/identifier) columns."""
    return [c for c in features.columns if c not in DISALLOWED_MODEL_FEATURES]


def get_numeric_feature_columns(features: pl.DataFrame) -> list[str]:
    """Numeric-only subset, for models that can't take native categoricals
    (logistic regression, WoE scorecard)."""
    allowed = set(get_model_feature_columns(features))
    numeric_types = {pl.Float32, pl.Float64, pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Boolean}
    return [c for c in features.columns if c in allowed and features.schema[c] in numeric_types]
