"""Real-time scoring API.

POST /score   features from the online state -> LightGBM -> approve / step_up / block + reasons
POST /report  an MED claim arrives: marks the payee (DICT) and the payer's device
GET  /health

The feature state is the same FeatureState used to build the training table. In production it
would live in a low-latency store (Redis / Aerospike) keyed by account and device; here it is
in-process so the latency numbers measure the model path, not the network.
"""

from __future__ import annotations

import math
import time

import lightgbm as lgb
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

from pixfraud.features.online import FEATURES, FeatureState

REASONS = {
    "payee_key_age_d_log": "chave Pix do recebedor criada há pouco tempo",
    "payee_account_age_d_log": "conta do recebedor aberta há pouco tempo",
    "payee_reports_known": "recebedor com marcação de fraude no DICT",
    "device_new_for_payer": "dispositivo novo para este cliente",
    "device_n_payers_7d": "dispositivo usado por vários clientes",
    "device_reported_payers": "dispositivo ligado a contestações",
    "secs_since_payer_last_tx_log": "sequência rápida de transferências",
    "payer_tx_1h": "muitas transferências na última hora",
    "payer_new_payees_24h": "vários recebedores novos nas últimas 24h",
    "payer_tx_24h": "muitas transferências nas últimas 24h",
    "payee_key_type": "tipo de chave Pix de risco",
    "payee_in_payers_24h": "recebedor recebendo de muitas pessoas",
    "payee_passthrough_24h": "recebedor repassa o que recebe",
    "payee_device_neighbors_reported": "recebedor ligado a contas marcadas",
    "payee_new_for_payer": "primeiro pagamento para este recebedor",
    "amount_vs_payer_max": "valor acima do maior já pago pelo cliente",
    "amount_vs_payer_mean": "valor muito acima do habitual",
    "amount_log": "valor alto",
    "hour": "horário incomum",
}


class ScoreRequest(BaseModel):
    tx_id: int
    ts: float = Field(description="seconds since day 0")
    payer_id: int
    payee_key: str
    amount: float = Field(gt=0)
    device_id: int
    channel: str = "key"


class ScoreResponse(BaseModel):
    tx_id: int
    score: float
    action: str
    reasons: list[str]
    latency_ms: float


class ReportRequest(BaseModel):
    tx_id: int


def create_app(state: FeatureState, booster: lgb.Booster, t_step: float, t_block: float) -> FastAPI:
    app = FastAPI(title="pix-fraud-detection")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "features": len(FEATURES)}

    @app.post("/score", response_model=ScoreResponse)
    def score(req: ScoreRequest) -> ScoreResponse:
        t0 = time.perf_counter()
        x = np.asarray(
            [state.features(req.ts, req.payer_id, req.payee_key, req.amount, req.device_id, req.channel)]
        )
        s = float(booster.predict(x)[0])
        action = "block" if s >= t_block else "step_up" if s >= t_step else "approve"
        reasons: list[str] = []
        if action != "approve":
            contrib = booster.predict(x, pred_contrib=True)[0][:-1]
            for i in np.argsort(-contrib)[:3]:
                if contrib[i] > 0 and not math.isnan(contrib[i]):
                    reasons.append(REASONS.get(FEATURES[i], FEATURES[i]))
        # record the payment once it is decided (blocked ones too: the attempt is a signal)
        state.update(req.tx_id, req.ts, req.payer_id, req.payee_key, req.amount, req.device_id)
        return ScoreResponse(
            tx_id=req.tx_id,
            score=s,
            action=action,
            reasons=reasons,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    @app.post("/report")
    def report(req: ReportRequest) -> dict:
        state.apply_report(req.tx_id)
        return {"ok": True}

    return app
