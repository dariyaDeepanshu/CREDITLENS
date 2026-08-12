"""Three baselines the champion model must beat, by a reported margin:

  (a) base rate       -- predict the training default rate for everyone
  (b) logistic-8       -- logistic regression on 8 hand-picked static fields
  (c) WoE scorecard     -- weight-of-evidence binned logistic regression,
                           the technique banks actually use

If the gradient booster can't clear (c) by a real margin, it doesn't deserve
to be the champion -- these aren't strawmen, (c) in particular is a genuine
production-grade technique.

Run: python -m creditlens.models.baselines
"""
from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from creditlens.data.loaders import load_raw
from creditlens.data.schema import TARGET
from creditlens.eval.metrics import compute_metrics
from creditlens.eval.splits import temporal_split
from creditlens.features.build_features import build_features
from creditlens.models.feature_list import BASELINE_8_FEATURES, get_numeric_feature_columns
from creditlens.models.mlflow_utils import get_experiment
from creditlens.models.woe import WoEEncoder


def base_rate_baseline(splits: dict[str, pd.DataFrame]) -> dict[str, float]:
    rate = splits["train"][TARGET].mean()
    y_test = splits["test"][TARGET].to_numpy()
    y_prob = np.full_like(y_test, fill_value=rate, dtype=float)
    return compute_metrics(y_test, y_prob), rate


def logistic_8_baseline(splits: dict[str, pd.DataFrame]) -> tuple[dict[str, float], Pipeline]:
    cols = BASELINE_8_FEATURES
    X_train = splits["train"].select(cols).to_pandas()
    y_train = splits["train"][TARGET].to_pandas()
    X_test = splits["test"].select(cols).to_pandas()
    y_test = splits["test"][TARGET].to_pandas()

    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    return compute_metrics(y_test, proba), pipe


def _select_scorecard_features(
    woe: WoEEncoder, X_train_woe: pd.DataFrame, iv_min: float = 0.02, corr_max: float = 0.85,
) -> list[str]:
    """Standard scorecard-building hygiene: drop features with negligible
    information value, then greedily drop the weaker of any pair of
    WoE-encoded features that are highly correlated. Without this, a plain
    logistic regression on dozens of collinear behavioural aggregates (they
    are all noisy proxies of the same underlying risk factor here, and
    typically are in real bureau data too) dilutes coefficients across
    near-duplicate columns and *underperforms* a small curated feature set
    -- exactly what we saw before adding this step."""
    iv_table = woe.information_value_table().set_index("feature")["information_value"]
    candidates = [f for f in X_train_woe.columns if iv_table.get(f, 0) >= iv_min]
    candidates.sort(key=lambda f: iv_table[f], reverse=True)

    kept: list[str] = []
    if not candidates:
        return list(X_train_woe.columns)
    corr = X_train_woe[candidates].corr().abs()
    for f in candidates:
        if all(corr.loc[f, k] < corr_max for k in kept):
            kept.append(f)
    return kept


def woe_scorecard_baseline(splits: dict[str, pd.DataFrame], features: list[str]) -> tuple[dict, WoEEncoder, LogisticRegressionCV, pd.DataFrame]:
    X_train = splits["train"].select(features).to_pandas()
    y_train = splits["train"][TARGET].to_pandas()
    X_test = splits["test"].select(features).to_pandas()
    y_test = splits["test"][TARGET].to_pandas()

    woe = WoEEncoder(n_bins=10).fit(X_train, y_train)
    X_train_woe = woe.transform(X_train)
    X_test_woe = woe.transform(X_test)

    selected = _select_scorecard_features(woe, X_train_woe)
    X_train_woe, X_test_woe = X_train_woe[selected], X_test_woe[selected]

    clf = LogisticRegressionCV(Cs=10, cv=5, scoring="roc_auc", max_iter=2000)
    clf.fit(X_train_woe, y_train)
    proba = clf.predict_proba(X_test_woe)[:, 1]
    iv_table = woe.information_value_table()
    iv_table["selected"] = iv_table["feature"].isin(selected)
    return compute_metrics(y_test, proba), woe, clf, iv_table


def main() -> None:
    get_experiment()
    tables = load_raw()
    features = build_features(tables)
    splits = temporal_split(features)
    numeric_cols = get_numeric_feature_columns(features)

    results = {}

    with mlflow.start_run(run_name="baseline_a_base_rate"):
        metrics, rate = base_rate_baseline(splits)
        mlflow.log_param("model", "base_rate")
        mlflow.log_param("predicted_rate", rate)
        mlflow.log_metrics(metrics)
        results["a_base_rate"] = metrics

    with mlflow.start_run(run_name="baseline_b_logistic_8"):
        metrics, _ = logistic_8_baseline(splits)
        mlflow.log_param("model", "logistic_8_features")
        mlflow.log_param("features", BASELINE_8_FEATURES)
        mlflow.log_metrics(metrics)
        results["b_logistic_8"] = metrics

    with mlflow.start_run(run_name="baseline_c_woe_scorecard"):
        metrics, woe, clf, iv_table = woe_scorecard_baseline(splits, numeric_cols)
        mlflow.log_param("model", "woe_scorecard")
        mlflow.log_param("n_features", len(numeric_cols))
        mlflow.log_metrics(metrics)
        results["c_woe_scorecard"] = metrics
        Path("reports/tables").mkdir(parents=True, exist_ok=True)
        iv_table.to_csv("reports/tables/woe_information_value.csv", index=False)

    Path("reports/tables").mkdir(parents=True, exist_ok=True)
    with open("reports/tables/baseline_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"{'model':20s} {'AUC':>8s} {'PR-AUC':>8s} {'KS':>8s} {'Brier':>8s} {'ECE':>8s}")
    for name, m in results.items():
        print(f"{name:20s} {m['auc']:8.4f} {m['pr_auc']:8.4f} {m['ks']:8.4f} {m['brier']:8.4f} {m['ece']:8.4f}")


if __name__ == "__main__":
    main()
