"""Champion model: LightGBM (Optuna-tuned) vs. CatBoost (native categorical
handling, quick comparison), trained on the same temporal split and feature
set as the baselines so the AUC/PR-AUC/KS uplift reported in the model card
is an apples-to-apples number. MLflow logs every trial; the better of the
two on validation AUC is promoted to "champion" and saved for the
calibration/threshold/fairness/API stages downstream.

Run: python -m creditlens.models.train_champion [--n-trials 30]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import optuna
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

from creditlens.data.loaders import load_raw
from creditlens.data.schema import TARGET
from creditlens.eval.metrics import compute_metrics
from creditlens.eval.splits import temporal_split
from creditlens.features.build_features import build_features
from creditlens.models.feature_list import CATEGORICAL_FEATURES, get_model_feature_columns
from creditlens.models.mlflow_utils import get_experiment

MODEL_DIR = Path("reports/models")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _prep(features: pd.DataFrame, feature_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    X = features[feature_cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype("category")
    return X


def _lgbm_objective(trial, X_train, y_train, X_val, y_val, cat_cols):
    params = {
        "objective": "binary",
        "metric": "auc",
        "verbosity": -1,
        "is_unbalance": True,
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 200),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "n_estimators": 1000,
        "random_state": 42,
    }
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    proba = model.predict_proba(X_val)[:, 1]
    return roc_auc_score(y_val, proba)


def train_lightgbm(splits, feature_cols, cat_cols, n_trials: int):
    X_train = _prep(splits["train"], feature_cols, cat_cols)
    y_train = splits["train"][TARGET]
    X_val = _prep(splits["val"], feature_cols, cat_cols)
    y_val = splits["val"][TARGET]

    # seeded sampler: Optuna's default TPESampler is unseeded, so repeated
    # runs of this script would otherwise find different hyperparameters
    # (and thus slightly different downstream numbers everywhere else) even
    # with identical data -- undermining the "regenerate and get the same
    # docs/MODEL_CARD.md numbers" promise in the model card.
    study = optuna.create_study(
        direction="maximize", study_name="lgbm_creditlens",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(
        lambda t: _lgbm_objective(t, X_train, y_train, X_val, y_val, cat_cols),
        n_trials=n_trials,
        show_progress_bar=False,
    )

    best_params = dict(study.best_params)
    best_params.update({"objective": "binary", "metric": "auc", "verbosity": -1,
                         "is_unbalance": True, "n_estimators": 1000, "random_state": 42})
    model = lgb.LGBMClassifier(**best_params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return model, study.best_params, study.best_value


def train_catboost(splits, feature_cols, cat_cols):
    X_train = splits["train"][feature_cols].copy()
    y_train = splits["train"][TARGET]
    X_val = splits["val"][feature_cols].copy()
    y_val = splits["val"][TARGET]
    for c in cat_cols:
        X_train[c] = X_train[c].astype(str)
        X_val[c] = X_val[c].astype(str)

    cat_idx = [feature_cols.index(c) for c in cat_cols]
    train_pool = Pool(X_train, y_train, cat_features=cat_idx)
    val_pool = Pool(X_val, y_val, cat_features=cat_idx)

    model = CatBoostClassifier(
        iterations=1000, depth=6, learning_rate=0.05,
        auto_class_weights="Balanced", eval_metric="AUC",
        early_stopping_rounds=50, verbose=False, random_seed=42,
    )
    model.fit(train_pool, eval_set=val_pool)
    proba = model.predict_proba(X_val)[:, 1]
    val_auc = roc_auc_score(y_val, proba)
    return model, val_auc, cat_idx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=30)
    args = parser.parse_args()

    get_experiment()
    tables = load_raw()
    features_pl = build_features(tables)
    splits_pl = temporal_split(features_pl)
    splits = {k: v.to_pandas() for k, v in splits_pl.items()}

    feature_cols = get_model_feature_columns(features_pl)
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in feature_cols]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(run_name="champion_lightgbm_optuna"):
        lgbm_model, best_params, val_auc = train_lightgbm(splits, feature_cols, cat_cols, args.n_trials)
        X_test = _prep(splits["test"], feature_cols, cat_cols)
        y_test = splits["test"][TARGET]
        proba_test = lgbm_model.predict_proba(X_test)[:, 1]
        lgbm_test_metrics = compute_metrics(y_test, proba_test)
        mlflow.log_params(best_params)
        mlflow.log_metric("val_auc", val_auc)
        mlflow.log_metrics({f"test_{k}": v for k, v in lgbm_test_metrics.items()})
        mlflow.lightgbm.log_model(lgbm_model, name="model")
        joblib.dump(lgbm_model, MODEL_DIR / "lightgbm.joblib")

    with mlflow.start_run(run_name="challenger_catboost"):
        cb_model, cb_val_auc, cat_idx = train_catboost(splits, feature_cols, cat_cols)
        X_test_cb = splits["test"][feature_cols].copy()
        for c in cat_cols:
            X_test_cb[c] = X_test_cb[c].astype(str)
        proba_test_cb = cb_model.predict_proba(X_test_cb)[:, 1]
        cb_test_metrics = compute_metrics(y_test, proba_test_cb)
        mlflow.log_metric("val_auc", cb_val_auc)
        mlflow.log_metrics({f"test_{k}": v for k, v in cb_test_metrics.items()})
        mlflow.catboost.log_model(cb_model, name="model")
        joblib.dump(cb_model, MODEL_DIR / "catboost.joblib")

    champion_name = "lightgbm" if val_auc >= cb_val_auc else "catboost"
    champion_proba = proba_test if champion_name == "lightgbm" else proba_test_cb

    with open(MODEL_DIR / "champion.json", "w") as f:
        json.dump({
            "champion": champion_name,
            "lightgbm": {"val_auc": val_auc, "test_metrics": lgbm_test_metrics, "best_params": best_params},
            "catboost": {"val_auc": cb_val_auc, "test_metrics": cb_test_metrics},
            "feature_cols": feature_cols,
            "categorical_cols": cat_cols,
        }, f, indent=2)

    pd.DataFrame({"SK_ID_CURR": splits["test"]["SK_ID_CURR"], TARGET: y_test, "proba": champion_proba}) \
        .to_parquet(MODEL_DIR / "champion_test_predictions.parquet")

    print(f"\nchampion: {champion_name}")
    print(f"{'model':12s} {'val AUC':>8s} {'test AUC':>9s} {'PR-AUC':>8s} {'KS':>8s} {'Brier':>8s} {'ECE':>8s}")
    print(f"{'lightgbm':12s} {val_auc:8.4f} {lgbm_test_metrics['auc']:9.4f} {lgbm_test_metrics['pr_auc']:8.4f} "
          f"{lgbm_test_metrics['ks']:8.4f} {lgbm_test_metrics['brier']:8.4f} {lgbm_test_metrics['ece']:8.4f}")
    print(f"{'catboost':12s} {cb_val_auc:8.4f} {cb_test_metrics['auc']:9.4f} {cb_test_metrics['pr_auc']:8.4f} "
          f"{cb_test_metrics['ks']:8.4f} {cb_test_metrics['brier']:8.4f} {cb_test_metrics['ece']:8.4f}")


if __name__ == "__main__":
    main()
