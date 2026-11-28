"""Run the scoring API on localhost:8000 with the state warmed up to day 50."""

import json
import pickle
from pathlib import Path

import lightgbm as lgb
import uvicorn

from pixfraud.features.build import make_state
from pixfraud.serving.app import create_app

ART = Path("artifacts")
DAY = 86_400.0

if __name__ == "__main__":
    sim = pickle.loads((ART / "sim.pkl").read_bytes())
    policy = json.loads((ART / "policy.json").read_text())
    state = make_state(sim)
    tx, rep = sim.transactions, sim.reports.sort_values("report_ts")
    r = 0
    for row in tx[tx.ts < 50 * DAY].itertuples(index=False):
        while r < len(rep) and rep.report_ts.iat[r] <= row.ts:
            state.apply_report(int(rep.tx_id.iat[r]))
            r += 1
        state.update(row.tx_id, row.ts, row.payer_id, row.payee_key, row.amount, row.device_id)
    booster = lgb.Booster(model_file=str(ART / "model.txt"))
    app = create_app(state, booster, policy["t_step"], policy["t_block"])
    uvicorn.run(app, host="127.0.0.1", port=8000)
