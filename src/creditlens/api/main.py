"""Decision API: given an applicant already known to the feature store
(SK_ID_CURR), returns approve/reject at the cost-optimal threshold, the
calibrated default probability, and the top-3 SHAP adverse-action reason
codes.

Deliberately does NOT accept raw applicant fields and recompute features
inline -- that's the whole point of putting Feast in front of it (see
creditlens.features.feast_setup and tests/test_train_serve_skew.py). A real
system would run the multi-table feature pipeline asynchronously as
applications/bureau data arrive and the API would do exactly what it does
here: a fast online-store lookup plus a model call.

Run: uvicorn creditlens.api.main:app --reload
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from creditlens.api.reasons import reason_text

MODEL_DIR = Path("reports/models")
TABLE_DIR = Path("reports/tables")
REPO_DIR = Path("feature_repo")

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    from feast import FeatureStore

    with open(MODEL_DIR / "champion.json") as f:
        champion_meta = json.load(f)
    with open(MODEL_DIR / "calibration_choice.json") as f:
        calib_meta = json.load(f)
    with open(TABLE_DIR / "cost_threshold.json") as f:
        threshold_meta = json.load(f)

    state["feature_cols"] = champion_meta["feature_cols"]
    state["cat_cols"] = champion_meta["categorical_cols"]
    state["champion_name"] = champion_meta["champion"]
    state["model"] = joblib.load(MODEL_DIR / f"{champion_meta['champion']}.joblib")
    state["calibrator"] = joblib.load(MODEL_DIR / "calibrator.joblib")
    state["calib_choice"] = calib_meta["chosen"]
    state["threshold"] = threshold_meta["empirical_optimal_threshold"]
    state["store"] = FeatureStore(repo_path=str(REPO_DIR))
    state["explainer"] = shap.TreeExplainer(state["model"])
    yield
    state.clear()


app = FastAPI(title="CreditLens Decision API", lifespan=lifespan)


class DecisionRequest(BaseModel):
    sk_id_curr: int


class ReasonCode(BaseModel):
    feature: str
    shap_contribution: float
    reason: str


class DecisionResponse(BaseModel):
    sk_id_curr: int
    decision: str
    calibrated_probability_of_default: float
    threshold: float
    reason_codes: list[ReasonCode]


@app.get("/health")
def health():
    return {"status": "ok", "champion_model": state.get("champion_name"), "threshold": state.get("threshold")}


def _fetch_features(sk_id_curr: int) -> pd.DataFrame:
    feature_refs = [f"applicant_features:{c}" for c in state["feature_cols"]]
    online = state["store"].get_online_features(
        features=feature_refs, entity_rows=[{"SK_ID_CURR": sk_id_curr}],
    ).to_df()
    if online.empty or online[state["feature_cols"][0]].isna().all():
        raise HTTPException(status_code=404, detail=f"SK_ID_CURR {sk_id_curr} not found in feature store")
    X = online[state["feature_cols"]].copy()
    # Feast's online store returns nullable numeric columns as pandas
    # `object` dtype; LightGBM/CatBoost require real numeric dtypes.
    for c in state["feature_cols"]:
        if c not in state["cat_cols"]:
            X[c] = pd.to_numeric(X[c], errors="coerce")
    return X


def _predict_proba(X: pd.DataFrame) -> float:
    X = X.copy()
    if state["champion_name"] == "catboost":
        for c in state["cat_cols"]:
            X[c] = X[c].astype(str)
    else:
        for c in state["cat_cols"]:
            X[c] = X[c].astype("category")
    raw = state["model"].predict_proba(X)[:, 1][0]
    calibrator = state["calibrator"]
    if state["calib_choice"] == "isotonic":
        return float(calibrator.predict([raw])[0])
    return float(calibrator.predict_proba([[raw]])[:, 1][0])


@app.post("/decision", response_model=DecisionResponse)
def decision(req: DecisionRequest) -> DecisionResponse:
    X = _fetch_features(req.sk_id_curr)
    calibrated_p = _predict_proba(X)
    threshold = state["threshold"]
    is_reject = calibrated_p >= threshold

    X_shap = X.copy()
    for c in state["cat_cols"]:
        X_shap[c] = X_shap[c].astype("category")
    shap_values = state["explainer"].shap_values(X_shap)[0]
    contributions = sorted(
        zip(state["feature_cols"], shap_values), key=lambda t: t[1], reverse=True,
    )
    top3 = [
        ReasonCode(feature=f, shap_contribution=float(v), reason=reason_text(f))
        for f, v in contributions[:3] if v > 0
    ]

    return DecisionResponse(
        sk_id_curr=req.sk_id_curr,
        decision="reject" if is_reject else "approve",
        calibrated_probability_of_default=calibrated_p,
        threshold=threshold,
        reason_codes=top3,
    )
