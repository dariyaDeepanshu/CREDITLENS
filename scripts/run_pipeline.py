"""Runs the full CreditLens pipeline end to end, in dependency order. Each
stage is also runnable standalone (see docs/MODEL_CARD.md "Reproduce") --
this just chains them for a single "does everything still work" run.

Run: python scripts/run_pipeline.py [--n-trials 40]
"""
from __future__ import annotations

import argparse
import subprocess
import sys

STAGES = [
    ("Materializing dataset", ["python", "-m", "creditlens.data.loaders"]),
    ("Leakage audit evidence", ["python", "-m", "creditlens.eval.leakage_experiment"]),
    ("Baselines (a/b/c)", ["python", "-m", "creditlens.models.baselines"]),
    ("Champion model (LightGBM + Optuna vs. CatBoost)", None),  # filled in below (needs --n-trials)
    ("Calibration", ["python", "-m", "creditlens.models.calibrate"]),
    ("Cost-sensitive threshold", ["python", "-m", "creditlens.models.cost_threshold"]),
    ("Fairness audit", ["python", "-m", "creditlens.fairness.audit"]),
    ("Monitoring / drift simulation", ["python", "-m", "creditlens.monitoring.simulate"]),
    ("Feast feature store setup", ["python", "-m", "creditlens.features.feast_setup"]),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=40)
    args = parser.parse_args()

    stages = list(STAGES)
    stages[3] = (
        "Champion model (LightGBM + Optuna vs. CatBoost)",
        ["python", "-m", "creditlens.models.train_champion", "--n-trials", str(args.n_trials)],
    )

    for name, cmd in stages:
        print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"\nStage failed: {name}", file=sys.stderr)
            sys.exit(result.returncode)

    print("\nAll stages complete. Run tests with: pytest")
    print("Start the API with: uvicorn creditlens.api.main:app --reload")


if __name__ == "__main__":
    main()
