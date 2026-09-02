"""Builds the engineered feature table, writes it as the Feast offline
source, applies the feature repo, and materializes the online store so the
API (creditlens.api.main) can serve by SK_ID_CURR lookup instead of
recomputing a multi-table join per request -- which is the whole point of a
feature store.

Run: python -m creditlens.features.feast_setup
"""
from __future__ import annotations

import datetime as dt
import shutil
import subprocess
import sys
from pathlib import Path

import polars as pl

from creditlens.data.loaders import load_raw
from creditlens.features.build_features import build_features

REPO_DIR = Path("feature_repo")
DATA_PATH = REPO_DIR / "data" / "features.parquet"


def _feast_cmd() -> list[str]:
    """Resolve the `feast` CLI without relying on it being on PATH -- when the
    pipeline runner launches this via sys.executable the venv's Scripts/bin
    dir is often not activated in the calling shell (Windows especially)."""
    sibling = Path(sys.executable).with_name("feast.exe" if sys.platform == "win32" else "feast")
    if sibling.exists():
        return [str(sibling)]
    found = shutil.which("feast")
    if found:
        return [found]
    # last resort: drive the click entry point through the current interpreter
    return [sys.executable, "-c", "from feast.cli.cli import cli; cli()"]


def write_offline_source() -> pl.DataFrame:
    tables = load_raw()
    features = build_features(tables)
    features = features.with_columns([
        pl.col("APPLICATION_DATE").cast(pl.Datetime("us")).alias("event_timestamp"),
        pl.lit(dt.datetime.now()).alias("created_timestamp"),
    ])
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.write_parquet(DATA_PATH)
    return features


def apply_and_materialize(up_to: dt.datetime | None = None) -> None:
    subprocess.run([*_feast_cmd(), "apply"], cwd=REPO_DIR, check=True)

    # local import so `feast apply` (which imports definitions.py, itself
    # importing this module's siblings) doesn't hit a circular import
    from feast import FeatureStore

    store = FeatureStore(repo_path=str(REPO_DIR))
    end = up_to or dt.datetime.now(dt.timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=dt.timezone.utc)
    store.materialize_incremental(end_date=end)


def main() -> None:
    print("Building engineered features and writing Feast offline source...")
    features = write_offline_source()
    print(f"Wrote {DATA_PATH} ({features.height} rows, {features.width} cols)")
    print("Applying feature repo and materializing online store...")
    apply_and_materialize()
    print("Done. Online store is ready for creditlens.api.main to serve from.")


if __name__ == "__main__":
    main()
