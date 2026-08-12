# CreditLens

Cost-sensitive credit-risk decisioning with fairness and drift monitoring.

A loan default risk platform that doesn't optimise AUC — it optimises expected
profit per applicant, calibrates its probabilities, audits itself for disparate
impact, and detects when the world has drifted away from its training data.

**The headline result**: the champion model beats the strongest baseline (a WoE
scorecard — the technique banks actually use) by only **+0.0039 AUC**. Calibrating
its probabilities and picking a profit-optimal decision threshold instead of 0.5
turns the decision policy from **losing** money on net to earning **cu 10,018** per
applicant in expected margin. The modelling wasn't the lever; the decision layer
was. Full numbers and derivation: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Why this project is shaped the way it is

Tabular data, imbalanced classes, a business decision at the end, and regulators
watching, is the single most common shape of real-world ML work. Most treatments
of this stop at a leaderboard metric. This one doesn't:

- **A leakage audit with real findings** — [`docs/LEAKAGE.md`](docs/LEAKAGE.md)
  documents a point-in-time bug that was found and fixed (and shows the AUC
  impact was nearly invisible, which is the actual lesson), plus mechanical
  enforcement in CI so a disallowed column reaching the model fails the build,
  not just the doc.
- **A temporal split, not a random one** — train on earlier applications, test
  on later ones, loudly, because a random split is the difference between an
  honest number and a fantasy.
- **Three baselines that mean something** — base rate, an 8-feature logistic,
  and a WoE + logistic scorecard (with real IV screening and correlation
  pruning — an unscreened version scores *worse* than the 8-feature baseline,
  which is itself a genuine, useful finding, documented in the model card).
- **A cost-sensitive decision layer**, not a 0.5 threshold — the profit-optimal
  threshold has a closed form here (`t* = margin/(margin+LGD) ≈ 0.118`) and lands
  nowhere near 0.5.
- **A real Fairlearn audit** with one mitigation tried, its actual accuracy cost
  measured, and an explicit discussion of why the mitigation tested (per-group
  thresholds) isn't straightforwardly legal to deploy as-is.
- **A feature store (Feast) with a train/serve skew test in CI** — the same
  `build_features()` backs both training and the online API, and
  `tests/test_train_serve_skew.py` proves Feast's historical and online
  retrieval both reproduce it exactly, not just assumes they do.
- **Monitoring that actually simulates drift** — 12 months of production
  traffic with an income-reporting shift, a bureau-score recalibration, and a
  brand-new region category, PSI/KS detection, and an automated retrain trigger
  (including a naive version that barely helps, and a recency-weighted version
  that does — both reported honestly).
- **Adverse-action reason codes** — every `/decision` response returns the
  top-3 SHAP contributors in plain English, because that's a legal requirement
  in real lending, not a nice-to-have.

## Architecture

```
Raw relational tables (7 tables, ~2.5M rows)
        │
        ▼
Feature pipeline (DuckDB SQL over Polars/Arrow frames — point-in-time
windowed aggregation, not naive pandas groupby)
        │
        ▼
Feast feature store (point-in-time-correct offline retrieval for
training, online SQLite store for serving) ──► tests/test_train_serve_skew.py
        │
        ▼
Models: base rate → logistic-8 → WoE scorecard → LightGBM (Optuna) / CatBoost
        │                                              (MLflow-tracked)
        ▼
Probability calibration (isotonic / Platt, fit on val only)
        │
        ▼
Cost-sensitive threshold optimiser (profit matrix, closed-form + swept)
        │
        ▼
Decision API (FastAPI) ──► SHAP top-3 adverse-action reason codes
        │
        ▼
Monitoring: PSI/KS drift (+ Evidently report), simulated 12mo production
stream with induced drift, automated retrain trigger
```

Tracking: MLflow (`mlruns.db`, sqlite backend) · Tuning: Optuna · Fairness:
Fairlearn · Explainability: SHAP · Feature store: Feast · CI: GitHub Actions.

## Data

**Default: synthetic.** The real Home Credit Default Risk competition requires a
Kaggle account and dataset acceptance, which this environment doesn't have
credentials for. `creditlens.data.synth` generates a schema-faithful stand-in — 7
tables, same column names/shapes as the real dataset, a genuine hidden risk factor
driving both features and target (so multi-table feature engineering carries real
signal, not decoration) — see the module docstring for the full generative design.

**Real data**: if you have Kaggle credentials, `python -m
creditlens.data.download_kaggle` fetches the real competition data and
`creditlens.data.loaders` picks it up automatically — no other code changes
needed. Two caveats apply to real-data runs (no published application dates, no
published region field); see `loaders._load_kaggle` docstring.

## Quickstart

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# full pipeline (data → baselines → champion → calibration → threshold →
# fairness → monitoring → feature store), ~2 minutes on the default synthetic
# dataset size
python scripts/run_pipeline.py

pytest                                          # leakage guards + train/serve skew

uvicorn creditlens.api.main:app --reload         # decision API
curl -X POST localhost:8000/decision -H 'Content-Type: application/json' \
  -d '{"sk_id_curr": 100001}'

python scripts/benchmark_latency.py              # p95 latency (needs the API running)
```

## Repo layout

```
src/creditlens/
  data/        synthetic generator, Kaggle adapter, raw-table loader
  features/    DuckDB point-in-time feature pipeline, Feast repo setup
  models/      baselines, WoE scorecard, LightGBM/CatBoost champion,
               calibration, cost-sensitive threshold
  fairness/    Fairlearn audit + mitigation
  monitoring/  PSI/KS drift, 12-month production simulation, retrain trigger
  api/         FastAPI decision service + SHAP reason codes
  eval/        shared metrics, temporal split, leakage-evidence experiment
feature_repo/  Feast feature repo (entities, feature views, online store)
docs/          LEAKAGE.md, MODEL_CARD.md
reports/       generated figures/tables/models (gitignored, regenerate via
               scripts/run_pipeline.py)
tests/         leakage enforcement, train/serve skew proof
```

## Stretch (not implemented — noted honestly, not silently skipped)

The original scope calls out reject inference (parcelling/augmentation for the
observed-outcomes-only-on-approved-loans selection bias), survival analysis for
time-to-default, and uplift modelling for credit-limit increases as stretch goals
beyond the core decisioning pipeline above. None are implemented here — the core
pipeline (leakage → features → models → calibration → cost threshold → fairness →
monitoring → serving) was the priority, and each stretch item is a substantial
project in its own right rather than an afternoon add-on.

## License

No license file included; treat as a portfolio/demonstration project.
