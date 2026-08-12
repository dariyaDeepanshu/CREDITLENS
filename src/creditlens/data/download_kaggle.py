"""Optional real-data path. If the user has Kaggle API credentials configured
(~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY env vars) this downloads
the real Home Credit Default Risk competition data into data/raw/kaggle/.
Everything downstream (loaders.py) will prefer these files over the synthetic
generator automatically once they exist.

Run: python -m creditlens.data.download_kaggle
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

COMPETITION = "home-credit-default-risk"
RAW_DIR = Path("data/raw/kaggle")


def has_credentials() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    return (Path.home() / ".kaggle" / "kaggle.json").exists()


def main() -> int:
    if not has_credentials():
        print(
            "No Kaggle credentials found (~/.kaggle/kaggle.json or "
            "KAGGLE_USERNAME/KAGGLE_KEY env vars). Skipping real-data download — "
            "the pipeline will use the synthetic dataset in creditlens.data.synth "
            "instead. See README.md 'Using real Kaggle data'.",
            file=sys.stderr,
        )
        return 1

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "competitions", "download", "-c", COMPETITION, "-p", str(RAW_DIR)],
        check=True,
    )
    for zf in RAW_DIR.glob("*.zip"):
        subprocess.run(["unzip", "-o", str(zf), "-d", str(RAW_DIR)], check=True)
    print(f"Downloaded and extracted to {RAW_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
