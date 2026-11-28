import lightgbm as lgb
import numpy as np
from fastapi.testclient import TestClient

from pixfraud.features.online import FEATURES, FeatureState
from pixfraud.serving.app import create_app

DAY = 86_400.0


def _app():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, len(FEATURES)))
    # fresh payee keys are risky in this toy model
    y = (X[:, FEATURES.index("payee_key_age_d_log")] < -1.2).astype(int)
    booster = lgb.train({"objective": "binary", "verbose": -1}, lgb.Dataset(X, y), 30)
    state = FeatureState({"evp:new": (10, 3, 0.0), "cpf:old": (20, 0, -900 * DAY)}, {10: 0.0, 20: -900 * DAY})
    return TestClient(create_app(state, booster, t_step=0.3, t_block=0.8))


def test_health():
    assert _app().get("/health").json()["status"] == "ok"


def test_score_returns_decision_and_updates_state():
    c = _app()
    body = {"tx_id": 1, "ts": 1000.0, "payer_id": 1, "payee_key": "cpf:old", "amount": 50.0, "device_id": 3}
    r = c.post("/score", json=body).json()
    assert r["action"] in {"approve", "step_up", "block"} and 0 <= r["score"] <= 1
    assert r["latency_ms"] < 50
    assert c.post("/report", json={"tx_id": 1}).json()["ok"]


def test_rejects_invalid_amount():
    body = {"tx_id": 1, "ts": 1.0, "payer_id": 1, "payee_key": "x", "amount": -5, "device_id": 1}
    assert _app().post("/score", json=body).status_code == 422
