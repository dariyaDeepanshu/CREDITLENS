"""Survival analysis: the follow-up columns must stay out of the model, the
(duration, event) pair must be internally consistent with TARGET, and the
concordance index must behave like a concordance index."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from statsmodels.duration.survfunc import SurvfuncRight

from creditlens.data.loaders import load_raw
from creditlens.eval.metrics import concordance_index
from creditlens.features.build_features import build_features
from creditlens.models.feature_list import get_model_feature_columns, get_numeric_feature_columns


@pytest.fixture(scope="module")
def tables():
    return load_raw(n_train_pool=4000, n_prod=500, seed=13, force_regen=True)


def test_survival_columns_never_a_model_feature(tables):
    feats = build_features(tables)
    for col in ("MONTHS_ON_BOOK", "DEFAULT_EVENT"):
        assert col in feats.columns
        assert col not in get_model_feature_columns(feats)
        assert col not in get_numeric_feature_columns(feats)


def test_event_implies_eventual_default_and_censoring_exists(tables):
    app = tables["application"]
    # every observed default event is an eventual defaulter
    assert app.filter(pl.col("DEFAULT_EVENT") == 1)["TARGET"].min() == 1
    # but some eventual defaulters are right-censored before the default shows
    censored_defaulters = app.filter((pl.col("TARGET") == 1) & (pl.col("DEFAULT_EVENT") == 0)).height
    assert censored_defaulters > 0
    assert app["MONTHS_ON_BOOK"].min() >= 1
    assert app["MONTHS_ON_BOOK"].max() <= 24


def test_concordance_index_extremes():
    dur = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    evt = np.array([1, 1, 1, 1, 1])
    assert concordance_index(dur, evt, risk_scores=-dur) == pytest.approx(1.0)  # risk ranks timing perfectly
    assert concordance_index(dur, evt, risk_scores=dur) == pytest.approx(0.0)   # exactly reversed
    rng = np.random.default_rng(0)
    c = concordance_index(dur, evt, risk_scores=rng.normal(size=5))
    assert 0.0 <= c <= 1.0


def test_km_survival_is_monotone_non_increasing(tables):
    app = tables["application"]
    sf = SurvfuncRight(app["MONTHS_ON_BOOK"].to_numpy(), app["DEFAULT_EVENT"].to_numpy())
    s = sf.surv_prob
    assert s[0] <= 1.0 + 1e-9
    assert np.all(np.diff(s) <= 1e-9)
