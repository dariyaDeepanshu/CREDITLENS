"""Concrete evidence for docs/LEAKAGE.md: trains the same quick LightGBM
model three ways and reports test AUC, so the leakage claims in that doc are
backed by a number instead of an assertion.

  A. clean       -- correct point-in-time features, LEAKY_* columns dropped
  B. pit_bug     -- features built with enforce_point_in_time=False
                    (instalments on still-open previous loans, due after the
                    current decision date, are allowed into the aggregates)
  C. target_leak -- clean features + the two LEAKY_* columns (built directly
                    from TARGET) left in

Run: python -m creditlens.eval.leakage_experiment
"""
from __future__ import annotations

import lightgbm as lgb
import polars as pl
from sklearn.metrics import roc_auc_score

from creditlens.data.loaders import load_raw
from creditlens.data.schema import DISALLOWED_MODEL_FEATURES, TARGET
from creditlens.eval.splits import temporal_split
from creditlens.features.build_features import build_features


def _fit_eval(feats: pl.DataFrame, extra_allowed: list[str] | None = None) -> float:
    splits = temporal_split(feats)
    drop = set(DISALLOWED_MODEL_FEATURES) - set(extra_allowed or [])
    # keep this experiment purely numeric/fast: drop string/bool columns
    # rather than encoding categoricals
    feature_cols = [c for c in feats.columns if c not in drop and feats.schema[c] != pl.Utf8
                    and feats.schema[c] != pl.Boolean]

    train, test = splits["train"], splits["test"]
    X_train, y_train = train.select(feature_cols).to_pandas(), train[TARGET].to_pandas()
    X_test, y_test = test.select(feature_cols).to_pandas(), test[TARGET].to_pandas()

    model = lgb.LGBMClassifier(n_estimators=150, max_depth=4, learning_rate=0.08,
                                subsample=0.8, colsample_bytree=0.8, verbosity=-1, random_state=42)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    return roc_auc_score(y_test, proba)


def main() -> None:
    tables = load_raw()

    clean_feats = build_features(tables, enforce_point_in_time=True)
    buggy_feats = build_features(tables, enforce_point_in_time=False)

    auc_clean = _fit_eval(clean_feats)
    auc_pit_bug = _fit_eval(buggy_feats)
    auc_target_leak = _fit_eval(
        clean_feats, extra_allowed=["LEAKY_TOTAL_PAID_AFTER_DECISION", "LEAKY_FINAL_LOAN_STATUS"]
    )

    rows = [
        ("A. clean (point-in-time correct, no leaky cols)", auc_clean),
        ("B. point-in-time bug (future instalments included)", auc_pit_bug),
        ("C. target leak (LEAKY_* columns included)", auc_target_leak),
    ]
    print(f"{'variant':55s} test AUC")
    for name, auc in rows:
        print(f"{name:55s} {auc:.4f}")

    out = "| Variant | Test AUC | Delta vs. clean |\n|---|---|---|\n"
    for name, auc in rows:
        out += f"| {name} | {auc:.4f} | {auc - auc_clean:+.4f} |\n"
    from pathlib import Path
    Path("reports/tables").mkdir(parents=True, exist_ok=True)
    Path("reports/tables/leakage_audit.md").write_text(out)
    print("\nWrote reports/tables/leakage_audit.md")


if __name__ == "__main__":
    main()
