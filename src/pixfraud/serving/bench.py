"""Latency benchmark: replay history into the state, then score test-period payments through HTTP."""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from fastapi.testclient import TestClient

from pixfraud.features.build import OUR_BANK, make_state
from pixfraud.serving.app import create_app

DAY = 86_400.0


def run_bench(art: Path, n: int = 3000, warm_until_day: float = 50.0) -> dict:
    with open(art / "sim.pkl", "rb") as f:
        sim = pickle.load(f)
    booster = lgb.Booster(model_file=str(art / "model.txt"))
    policy = json.loads((art / "policy.json").read_text())

    state = make_state(sim)
    tx = sim.transactions
    rep = sim.reports.sort_values("report_ts")
    hist = tx[tx.ts < warm_until_day * DAY]
    t0 = time.time()
    r, rts, rid = 0, rep.report_ts.to_numpy(), rep.tx_id.to_numpy()
    for row in hist.itertuples(index=False):
        while r < len(rts) and rts[r] <= row.ts:
            state.apply_report(int(rid[r]))
            r += 1
        state.update(row.tx_id, row.ts, row.payer_id, row.payee_key, row.amount, row.device_id)
    warm_s = time.time() - t0

    own = set(sim.accounts.account_id[(sim.accounts.bank == OUR_BANK) & (sim.accounts.kind == "customer")])
    live = tx[(tx.ts >= warm_until_day * DAY)]
    live = live[live.payer_id.isin(own)].head(n)

    client = TestClient(create_app(state, booster, policy["t_step"], policy["t_block"]))
    e2e, inner, actions = [], [], {}
    for row in live.itertuples(index=False):
        body = {
            "tx_id": int(row.tx_id),
            "ts": float(row.ts),
            "payer_id": int(row.payer_id),
            "payee_key": row.payee_key,
            "amount": float(row.amount),
            "device_id": int(row.device_id),
            "channel": row.channel,
        }
        t = time.perf_counter()
        resp = client.post("/score", json=body).json()
        e2e.append((time.perf_counter() - t) * 1000)
        inner.append(resp["latency_ms"])
        actions[resp["action"]] = actions.get(resp["action"], 0) + 1

    def pct(a):
        a = np.asarray(a)
        return {p: round(float(np.percentile(a, q)), 2) for p, q in [("p50", 50), ("p95", 95), ("p99", 99)]}

    return {
        "requests": len(e2e),
        "state_warmup": {"payments_replayed": len(hist), "seconds": round(warm_s, 1)},
        "scoring_ms": pct(inner),
        "http_in_process_ms": pct(e2e),
        "actions": actions,
        "note": "one process, Apple-silicon laptop; HTTP via FastAPI TestClient (no network)",
    }
