"""Vercel Python serverless function: the CreditLens decision endpoint.

Reproduces creditlens.api.main exactly, minus the Feast lookup (the sampled
feature table shipped in model_bundle/ stands in for the online store):

    booster.predict -> Platt sigmoid -> cost-optimal threshold
    -> top-3 pred_contrib reason codes

Deps: numpy + lightgbm only (see web/requirements.txt). The model artefacts
are produced by scripts/export_web_bundle.py from a completed pipeline run.

    GET  /api/decision                -> service metadata + sample applicant ids
    GET  /api/decision?sk_id_curr=NNN  -> decision for that applicant
    POST /api/decision  {"sk_id_curr": NNN}
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import lightgbm as lgb
import numpy as np

_DIR = Path(__file__).parent / "model_bundle"
_META = json.loads((_DIR / "meta.json").read_text())
_APPLICANTS = json.loads((_DIR / "applicants.json").read_text())
_BOOSTER = lgb.Booster(model_file=str(_DIR / "booster.txt"))

_FEATURES: list[str] = _META["feature_cols"]
_CAT: list[str] = _META["categorical_cols"]
_CAT_ORDER: dict[str, list[str]] = _META["cat_order"]
_A, _C = _META["platt"]["a"], _META["platt"]["c"]
_T = _META["threshold"]
_REASONS = json.loads((_DIR / "reason_templates.json").read_text())


def _reason_text(feature: str) -> str:
    return _REASONS.get(feature, "Model factor: " + feature.replace("_", " ").strip().capitalize())


def _encode(feats: dict) -> np.ndarray:
    row = np.empty(len(_FEATURES), dtype=float)
    for i, col in enumerate(_FEATURES):
        v = feats.get(col)
        if col in _CAT:
            order = _CAT_ORDER[col]
            row[i] = order.index(v) if v in order else np.nan
        else:
            row[i] = np.nan if v is None else float(v)
    return row.reshape(1, -1)


def decide(sk_id_curr: int) -> dict:
    rec = _APPLICANTS.get(str(sk_id_curr))
    if rec is None:
        return {"error": f"SK_ID_CURR {sk_id_curr} not in the demo feature set",
                "hint": "GET /api/decision lists the available sample ids"}

    X = _encode(rec["features"])
    raw = float(_BOOSTER.predict(X)[0])
    calibrated = 1.0 / (1.0 + np.exp(-(_A * raw + _C)))
    contrib = _BOOSTER.predict(X, pred_contrib=True)[0]

    ranked = sorted(range(len(_FEATURES)), key=lambda j: contrib[j], reverse=True)
    reason_codes = [
        {"feature": _FEATURES[j],
         "shap_contribution": round(float(contrib[j]), 4),
         "reason": _reason_text(_FEATURES[j])}
        for j in ranked[:3] if contrib[j] > 0
    ]

    return {
        "sk_id_curr": sk_id_curr,
        "decision": "reject" if calibrated >= _T else "approve",
        "calibrated_probability_of_default": round(float(calibrated), 4),
        "threshold": _T,
        "reason_codes": reason_codes,
        "protected_attributes_not_used_by_model": rec["protected"],
        "actual_outcome_synthetic_ground_truth": rec["actual_outcome"],
    }


def _service_info() -> dict:
    ids = sorted(int(k) for k in _APPLICANTS)
    return {
        "service": "CreditLens decision API (Vercel demo)",
        "champion": _META["champion"],
        "n_model_features": len(_FEATURES),
        "cost_optimal_threshold": _T,
        "analytic_threshold": _META["analytic_threshold"],
        "n_sample_applicants": len(ids),
        "sample_ids_preview": ids[:25],
        "usage": "GET or POST with sk_id_curr",
    }


class handler(BaseHTTPRequestHandler):
    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, indent=2).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        qs = parse_qs(urlparse(self.path).query)
        raw_id = qs.get("sk_id_curr", [None])[0]
        if raw_id is None:
            return self._send(200, _service_info())
        try:
            result = decide(int(raw_id))
        except ValueError:
            return self._send(400, {"error": "sk_id_curr must be an integer"})
        self._send(200 if "error" not in result else 404, result)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length) or "{}")
            sk = int(payload["sk_id_curr"])
        except (ValueError, KeyError, json.JSONDecodeError):
            return self._send(400, {"error": "body must be {\"sk_id_curr\": <int>}"})
        result = decide(sk)
        self._send(200 if "error" not in result else 404, result)
