"""Schema constants shared across the synthetic generator, real-data loader,
and feature pipeline. Column names mirror the real Home Credit Default Risk
Kaggle dataset so that swapping in real CSVs (via download_kaggle.py) requires
no changes downstream of `loaders.py`.
"""
from __future__ import annotations

ENTITY_KEY = "SK_ID_CURR"
PREV_KEY = "SK_ID_PREV"
BUREAU_KEY = "SK_ID_BUREAU"
TARGET = "TARGET"
DECISION_DATE = "APPLICATION_DATE"  # not in the real Kaggle set; we add it so a
# genuine temporal split is possible. Real DAYS_* columns are offsets relative
# to this date, exactly as in the Kaggle data (negative = in the past).

# Sentinel used by the real dataset for "not employed" (pensioners/unemployed) —
# reproduced here on purpose because it is a well-known real-world data-quality
# trap: naively imputing/mean-filling DAYS_EMPLOYED corrupts the feature for the
# ~18% of applicants who carry this sentinel. See docs/LEAKAGE.md.
DAYS_EMPLOYED_SENTINEL = 365_243

TABLES = [
    "application",
    "bureau",
    "bureau_balance",
    "previous_application",
    "pos_cash_balance",
    "installments_payments",
    "credit_card_balance",
]

PROTECTED_ATTRIBUTES = ["CODE_GENDER", "AGE_BAND", "REGION_GROUP"]

# Features that must NEVER be fed to the model — either direct protected
# attributes/proxies (fairness + legal) or post-decision information
# (leakage). Enforced by a unit test (tests/test_leakage.py) so this list is
# load-bearing, not documentation.
DISALLOWED_MODEL_FEATURES = [
    "CODE_GENDER",
    "AGE_BAND",
    "REGION_GROUP",
    ENTITY_KEY,
    TARGET,
    DECISION_DATE,
    # deliberately-leaky features kept in the raw data for the leakage-audit
    # exercise (src/creditlens/eval/leakage_experiment.py) — never allowed in
    # the production feature set.
    "LEAKY_TOTAL_PAID_AFTER_DECISION",
    "LEAKY_FINAL_LOAN_STATUS",
    # operational / post-hoc columns used only by the stretch analyses
    # (docs/REJECT_INFERENCE.md, docs/SURVIVAL.md): a historical accept/reject
    # flag and a (follow-up length, default-within-window) survival pair. Not
    # decision-time inputs — see creditlens.data.synth._gen_portfolio_dynamics.
    "HIST_APPROVED",
    "MONTHS_ON_BOOK",
    "DEFAULT_EVENT",
]
