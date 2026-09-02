"""Runs the full CreditLens pipeline end to end, in dependency order. Each
stage is also runnable standalone (see docs/MODEL_CARD.md "Reproduce") --
this just chains them for a single "does everything still work" run.

Run: python scripts/run_pipeline.py [--n-trials 40]
"""
from __future__ import annotations

import argparse
import subprocess
import sys

PY = [sys.executable, "-m"]

STAGES = [
    ("Materializing dataset", [*PY, "creditlens.data.loaders"]),
    ("Leakage audit evidence", [*PY, "creditlens.eval.leakage_experiment"]),
    ("Baselines (a/b/c)", [*PY, "creditlens.models.baselines"]),
    ("Champion model (LightGBM + Optuna vs. CatBoost)", None),  # filled in below (needs --n-trials)
    ("Calibration", [*PY, "creditlens.models.calibrate"]),
    ("Cost-sensitive threshold", [*PY, "creditlens.models.cost_threshold"]),
    ("Fairness audit", [*PY, "creditlens.fairness.audit"]),
    ("Monitoring / drift simulation", [*PY, "creditlens.monitoring.simulate"]),
    ("Feast feature store setup", [*PY, "creditlens.features.feast_setup"]),
    ("Stretch: reject inference", [*PY, "creditlens.eval.reject_inference"]),
    ("Stretch: survival analysis (time-to-default)", [*PY, "creditlens.models.survival"]),
    ("Stretch: uplift modelling (credit-limit increase)", [*PY, "creditlens.models.uplift"]),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=40)
    args = parser.parse_args()

    stages = list(STAGES)
    stages[3] = (
        "Champion model (LightGBM + Optuna vs. CatBoost)",
        [*PY, "creditlens.models.train_champion", "--n-trials", str(args.n_trials)],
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
