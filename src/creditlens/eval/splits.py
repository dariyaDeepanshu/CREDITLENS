"""Temporal train/validation/test split.

The single most common mistake in this kind of project is a random split,
which lets the model see applicants from 2018 while being "tested" on
applicants from 2017 -- a leak of exactly the kind that never shows up
offline and quietly inflates every number, then falls apart in production
because production is always in the future relative to training. We split
strictly on APPLICATION_DATE instead: train on the earliest slice, validate
on the next, test on the most recent. No shuffling, ever.

The synthetic (and real-data-adapter) training pool spans 2017-01 to
2018-12 (24 months). We use:
  train: 2017-01 to 2018-02  (14 months)
  val:   2018-03 to 2018-07  (5 months)
  test:  2018-08 to 2018-12  (5 months)
The separate 2019 "production stream" (data/raw/*/​*.parquet is_prod flag) is
never part of this split -- it exists only for the monitoring simulation
(creditlens.monitoring), so the model never trains or is model-selected on
it, matching how a real deployment would work.
"""
from __future__ import annotations

import datetime as dt

import polars as pl

TRAIN_END = dt.date(2018, 2, 28)
VAL_END = dt.date(2018, 7, 31)
TEST_END = dt.date(2018, 12, 31)


def temporal_split(df: pl.DataFrame, date_col: str = "APPLICATION_DATE") -> dict[str, pl.DataFrame]:
    d = df[date_col]
    train = df.filter(d <= TRAIN_END)
    val = df.filter((d > TRAIN_END) & (d <= VAL_END))
    test = df.filter((d > VAL_END) & (d <= TEST_END))
    return {"train": train, "val": val, "test": test}
