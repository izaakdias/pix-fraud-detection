"""Replay the event stream through FeatureState to build a point-in-time training table."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pixfraud.features.online import FEATURES, KEY_TYPES, FeatureState
from pixfraud.sim.simulator import SimOutput

OUR_BANK = 0


def make_state(sim: SimOutput) -> FeatureState:
    keys = sim.keys
    key_info = {
        k: (int(a), KEY_TYPES[t], float(c))
        for k, a, t, c in zip(keys.key, keys.account_id, keys.key_type, keys.created_ts)
    }
    acc = sim.accounts
    created = dict(zip(acc.account_id.astype(int), acc.created_ts.astype(float)))
    own = set(acc.account_id[acc.bank == OUR_BANK].astype(int))
    return FeatureState(key_info, created, own)


def build_features(sim: SimOutput) -> tuple[pd.DataFrame, FeatureState]:
    tx = sim.transactions
    rep = sim.reports.sort_values("report_ts")
    rep_ts = rep.report_ts.to_numpy()
    rep_id = rep.tx_id.to_numpy()
    state = make_state(sim)

    rows = np.empty((len(tx), len(FEATURES)), dtype=np.float32)
    r = 0
    cols = zip(tx.tx_id, tx.ts, tx.payer_id, tx.payee_key, tx.amount, tx.device_id, tx.channel)
    for i, (tid, ts, payer, pkey, amt, dev, ch) in enumerate(cols):
        while r < len(rep_ts) and rep_ts[r] <= ts:  # reports known before this payment
            state.apply_report(int(rep_id[r]))
            r += 1
        rows[i] = state.features(ts, payer, pkey, amt, dev, ch)
        state.update(tid, ts, payer, pkey, amt, dev)

    out = pd.DataFrame(rows, columns=FEATURES)
    first_report = rep.groupby("tx_id").report_ts.min()
    meta_cols = ["tx_id", "ts", "payer_id", "payee_id", "amount", "typology", "attack_id", "is_fraud"]
    meta = tx[meta_cols + (["tactic"] if "tactic" in tx else [])].copy()
    meta["report_ts"] = meta.tx_id.map(first_report).fillna(np.inf).to_numpy()
    acc = sim.accounts.set_index("account_id")
    meta["payer_kind"] = meta.payer_id.map(acc.kind)
    meta["payer_bank"] = meta.payer_id.map(acc.bank)
    return pd.concat([meta.reset_index(drop=True), out], axis=1), state
