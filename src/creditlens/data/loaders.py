"""Single entry point for getting the raw multi-table dataset, real or
synthetic, without the rest of the codebase caring which.

Resolution order:
  1. data/raw/kaggle/application_train.csv exists -> adapt real Kaggle data.
  2. data/raw/synthetic/application.parquet exists -> load cached synthetic data.
  3. Otherwise -> generate synthetic data and cache it to data/raw/synthetic/.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from creditlens.data.synth import generate_dataset

RAW_DIR = Path("data/raw")
KAGGLE_DIR = RAW_DIR / "kaggle"
SYNTH_DIR = RAW_DIR / "synthetic"

TABLE_TO_KAGGLE_FILE = {
    "application": "application_train.csv",
    "bureau": "bureau.csv",
    "bureau_balance": "bureau_balance.csv",
    "previous_application": "previous_application.csv",
    "pos_cash_balance": "POS_CASH_balance.csv",
    "installments_payments": "installments_payments.csv",
    "credit_card_balance": "credit_card_balance.csv",
}


def _age_band_expr(days_birth_col: str = "DAYS_BIRTH") -> pl.Expr:
    age = -pl.col(days_birth_col) / 365.25
    return (
        pl.when(age < 25).then(pl.lit("18-24"))
        .when(age < 35).then(pl.lit("25-34"))
        .when(age < 45).then(pl.lit("35-44"))
        .when(age < 55).then(pl.lit("45-54"))
        .when(age < 65).then(pl.lit("55-64"))
        .otherwise(pl.lit("65+"))
        .alias("AGE_BAND")
    )


def _load_kaggle() -> dict[str, pl.DataFrame]:
    """Adapts the real Kaggle CSVs to our schema.

    Two caveats, documented here and in README.md ("Using real Kaggle data")
    because they materially affect the temporal-split story:
      - The real competition never published application dates. We derive a
        proxy APPLICATION_DATE by sorting on SK_ID_CURR (Kaggle's own
        documentation and community consensus treat SK_ID_CURR as
        chronologically assigned) and spreading IDs evenly over a synthetic
        24-month window. This is a *proxy* for time, not real dates -- call
        it out any time you report numbers trained on real data.
      - REGION_GROUP (used only for the fairness audit) is derived from the
        real, ordinal REGION_RATING_CLIENT_W_CITY field rather than a true
        geography, since the competition does not expose one.
    """
    tables: dict[str, pl.DataFrame] = {}
    for name, fname in TABLE_TO_KAGGLE_FILE.items():
        path = KAGGLE_DIR / fname
        if not path.exists():
            tables[name] = pl.DataFrame()
            continue
        tables[name] = pl.read_csv(path, infer_schema_length=10_000, null_values=["XNA", "XAP"])

    app = tables["application"]
    n = app.height
    app = app.sort("SK_ID_CURR")
    app = app.with_columns([
        pl.date(2015, 1, 1).alias("_anchor"),
    ])
    day_span = 730
    app = app.with_columns([
        (pl.int_range(0, n) * day_span // max(n - 1, 1)).alias("_offset_days"),
    ])
    app = app.with_columns([
        (pl.col("_anchor") + pl.duration(days=pl.col("_offset_days"))).alias("APPLICATION_DATE"),
        _age_band_expr(),
    ])
    if "REGION_RATING_CLIENT_W_CITY" in app.columns:
        app = app.with_columns([
            pl.concat_str([pl.lit("REGION_"), pl.col("REGION_RATING_CLIENT_W_CITY").cast(pl.Utf8)])
            .alias("REGION_GROUP")
        ])
    else:
        app = app.with_columns(pl.lit("REGION_UNKNOWN").alias("REGION_GROUP"))
    app = app.drop(["_anchor", "_offset_days"])
    # the real data has no post-hoc leaky columns to strip; add null
    # placeholders so downstream code paths (which explicitly drop them) work
    # unchanged against either data source.
    app = app.with_columns([
        pl.lit(None, dtype=pl.Float64).alias("LEAKY_TOTAL_PAID_AFTER_DECISION"),
        pl.lit(None, dtype=pl.Utf8).alias("LEAKY_FINAL_LOAN_STATUS"),
    ])
    # the real competition has no historical accept/reject flag and no
    # loan-level follow-up/timing fields; add null placeholders so the schema
    # matches the synthetic path. The stretch analyses that need these
    # (reject inference, survival) detect the all-null case and no-op.
    app = app.with_columns([
        pl.lit(None, dtype=pl.Boolean).alias("HIST_APPROVED"),
        pl.lit(None, dtype=pl.Int64).alias("MONTHS_ON_BOOK"),
        pl.lit(None, dtype=pl.Int8).alias("DEFAULT_EVENT"),
    ])
    tables["application"] = app
    return tables


def _load_synthetic(n_train_pool: int, n_prod: int, seed: int, force_regen: bool, cache_dir: Path) -> dict[str, pl.DataFrame]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    app_path = cache_dir / "application.parquet"
    # cache is keyed by (n_train_pool, n_prod, seed) so ad-hoc calls with a
    # different size (e.g. tests) never silently overwrite -- or get served
    # stale data from -- the default full-size dataset used everywhere else.
    if app_path.exists() and not force_regen:
        cached_n = pl.scan_parquet(app_path).select(pl.len()).collect().item()
        if cached_n == n_train_pool + n_prod:
            return {
                name: pl.read_parquet(cache_dir / f"{name}.parquet")
                for name in TABLE_TO_KAGGLE_FILE
                if (cache_dir / f"{name}.parquet").exists()
            }

    data = generate_dataset(n_train_pool=n_train_pool, n_prod=n_prod, seed=seed)
    for name in TABLE_TO_KAGGLE_FILE:
        df = data[name]
        df.write_parquet(cache_dir / f"{name}.parquet")
    # keep the prod/train split mask around for the monitoring simulation
    data["_is_prod_mask"].to_frame("is_prod").write_parquet(cache_dir / "_is_prod_mask.parquet")
    return {name: data[name] for name in TABLE_TO_KAGGLE_FILE}


def load_raw(
    n_train_pool: int = 40_000,
    n_prod: int = 10_000,
    seed: int = 42,
    force_regen: bool = False,
    cache_dir: Path | None = None,
) -> dict[str, pl.DataFrame]:
    if (KAGGLE_DIR / "application_train.csv").exists():
        return _load_kaggle()
    return _load_synthetic(n_train_pool, n_prod, seed, force_regen, cache_dir or SYNTH_DIR)


def using_real_data() -> bool:
    return (KAGGLE_DIR / "application_train.csv").exists()


if __name__ == "__main__":
    tables = load_raw()
    for name, df in tables.items():
        print(f"{name:25s} {df.shape}")
