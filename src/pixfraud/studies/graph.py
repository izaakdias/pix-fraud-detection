"""Study 5: hand-built graph features vs graph learning.

The main model's graph signal is hand-built and real-time: payee inflow and pass-through, devices
shared across payers, reported neighbors one hop away. The usual question in an interview is "why no
GNN?". This study compares the hand-built features with two standard graph methods, under the same
constraints the bank has:

  risk_ppr   Personalized PageRank seeded at accounts with a DICT fraud mark, over the graph bank 0
             can see (payments where one side is our customer, devices of our customers). Divided by
             node degree, so busy merchants do not look risky just for being central. Features: the
             payee's and the device's risk.
  svd16      16-dim spectral embedding of the same graph (truncated SVD of the normalized adjacency).
             The basis is fit once on the training graph (day 35); later nodes are folded in through
             their edges, so a new account gets an embedding as soon as it has edges.

Both are recomputed once a day from edges and reports known before that day (a nightly batch), so
they are point-in-time and up to 24 h stale. The hand-built features update on every payment.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds

from pixfraud.models.train import victim_rows
from pixfraud.sim.config import SimConfig
from pixfraud.sim.simulator import simulate
from pixfraud.studies.common import (
    DATA,
    DAY,
    FEATURES,
    SEEDS,
    TRAIN_END,
    VALID_END,
    agg,
    dump,
    fit,
    metrics,
)

HAND_GRAPH = [
    "device_n_payers_7d",
    "device_reported_payers",
    "payee_in_n_total",
    "payee_in_payers_24h",
    "payee_in_amt_24h_log",
    "payee_passthrough_24h",
    "payee_device_neighbors_reported",
]
PPR = ["payee_risk_ppr", "device_risk_ppr"]
SVD = [f"payee_svd_{i}" for i in range(16)]
ALPHA = 0.15


def _visible_edges(df: pd.DataFrame, device: np.ndarray, n_acc: int):
    """Edges bank 0 can see, sorted by time: (ts, u, v)."""
    own_payer = (df.payer_bank == 0).to_numpy()
    own_payee = (df.payee_same_bank == 1).to_numpy()
    pay = own_payer | own_payee
    ts, payer, payee = df.ts.to_numpy(), df.payer_id.to_numpy(), df.payee_id.to_numpy()
    e_ts = [ts[pay]]
    e_u, e_v = [payer[pay]], [payee[pay]]
    dev = own_payer & (device >= 0)
    e_ts.append(ts[dev])
    e_u.append(payer[dev])
    e_v.append(n_acc + device[dev])
    t, u, v = np.concatenate(e_ts), np.concatenate(e_u), np.concatenate(e_v)
    o = np.argsort(t, kind="stable")
    return t[o], u[o], v[o]


def _adj(u, v, n):
    a = sp.coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n)).tocsr()
    a = a + a.T
    a.data = np.log1p(a.data)
    return a


def _ppr(a: sp.csr_matrix, seeds: np.ndarray, iters: int = 25) -> np.ndarray:
    deg = np.asarray(a.sum(1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
    pt = (sp.diags(inv) @ a).T.tocsr()
    s = seeds / seeds.sum() if seeds.sum() else seeds
    p = s.copy()
    for _ in range(iters):
        p = ALPHA * s + (1 - ALPHA) * (pt @ p)
    return np.log1p(1e6 * p * inv)  # degree-normalized risk, log-scaled


def _norm(a):
    deg = np.asarray(a.sum(1)).ravel()
    d = sp.diags(np.divide(1.0, np.sqrt(deg), out=np.zeros_like(deg), where=deg > 0))
    return d @ a @ d


def graph_features(seed: int) -> tuple[pd.DataFrame, dict]:
    all_tx = pd.read_parquet(DATA / "processed" / f"features_seed{seed}.parquet")
    sim = simulate(SimConfig(seed=seed, n_customers=40_000))
    tx = sim.transactions
    assert np.allclose(tx.ts.to_numpy(), all_tx.ts.to_numpy()), "cached features do not match the simulator"
    device = tx.device_id.to_numpy()
    n_acc = int(max(tx.payer_id.max(), tx.payee_id.max())) + 1
    n = n_acc + int(device.max()) + 1
    et, eu, ev = _visible_edges(all_tx, device, n_acc)

    rep = all_tx[np.isfinite(all_tx.report_ts)][["payee_id", "report_ts"]].sort_values("report_ts")
    vic = victim_rows(all_tx.assign(device_id=device))
    vday = np.floor(vic.ts / DAY).astype(int).to_numpy()
    out = np.zeros((len(vic), len(PPR) + len(SVD)), dtype=np.float32)

    # spectral basis from the training graph, fixed afterwards
    k = int(np.searchsorted(et, TRAIN_END * DAY))
    t0 = time.time()
    _, s_vals, vt = svds(_norm(_adj(eu[:k], ev[:k], n)), k=16, random_state=0)
    basis = vt.T / s_vals
    timing = {"svd_basis_s": time.time() - t0, "daily_ppr_s": [], "daily_foldin_s": []}

    for day_ in range(1, int(vday.max()) + 1):
        rows = np.flatnonzero(vday == day_)
        if not len(rows):
            continue
        k = int(np.searchsorted(et, day_ * DAY))
        a = _adj(eu[:k], ev[:k], n)
        known = rep[rep.report_ts < day_ * DAY]
        seeds = np.bincount(known.payee_id.to_numpy(), minlength=n).astype(float)
        t0 = time.time()
        risk = _ppr(a, seeds)
        timing["daily_ppr_s"].append(time.time() - t0)
        t0 = time.time()
        emb = _norm(a) @ basis
        timing["daily_foldin_s"].append(time.time() - t0)
        r = vic.iloc[rows]
        dev = r.device_id.to_numpy()
        out[rows, 0] = risk[r.payee_id.to_numpy()]
        out[rows, 1] = np.where(dev >= 0, risk[n_acc + np.maximum(dev, 0)], 0.0)
        out[rows, 2:] = emb[r.payee_id.to_numpy()]
    feats = pd.DataFrame(out, columns=PPR + SVD, index=vic.index)
    timing = {
        "svd_basis_s": round(timing["svd_basis_s"], 2),
        "daily_ppr_s_mean": round(float(np.mean(timing["daily_ppr_s"])), 3),
        "daily_foldin_s_mean": round(float(np.mean(timing["daily_foldin_s"])), 3),
        "graph_nodes": n,
        "visible_edges": len(et),
    }
    return pd.concat([vic.reset_index(drop=True), feats.reset_index(drop=True)], axis=1), timing


VARIANTS = {
    "hand_built (main model)": FEATURES,
    "no_graph_features": [f for f in FEATURES if f not in HAND_GRAPH],
    "hand_built + risk_ppr": FEATURES + PPR,
    "hand_built + svd16": FEATURES + SVD,
    "hand_built + ppr + svd16": FEATURES + PPR + SVD,
    "no_hand_graph + ppr + svd16": [f for f in FEATURES if f not in HAND_GRAPH] + PPR + SVD,
}


def run_seed(seed: int) -> dict:
    df, timing = graph_features(seed)
    d = (df.ts / DAY).to_numpy()
    tr, va, te = df[d < TRAIN_END], df[(d >= TRAIN_END) & (d < VALID_END)], df[d >= VALID_END]
    y = (tr.report_ts <= VALID_END * DAY).to_numpy().astype(int)
    yv = (va.report_ts <= (VALID_END + 7) * DAY).to_numpy().astype(int)
    res = {}
    for name, feats in VARIANTS.items():
        m = fit(tr, y, va, yv, feats=feats)
        s = m.predict(te[feats])
        r = metrics(te, s)
        # recall per typology at the 0.5% budget
        thr = np.quantile(s, 0.995)
        f = te.assign(flag=s >= thr)[te.is_fraud == 1]
        r.update({f"recall_{t}": float(g.flag.mean()) for t, g in f.groupby("typology")})
        if name == "hand_built + ppr + svd16":
            imp = pd.Series(m.feature_importance("gain"), index=feats)
            r["gain_share_ppr"] = float(imp[PPR].sum() / imp.sum())
            r["gain_share_svd"] = float(imp[SVD].sum() / imp.sum())
            r["gain_share_hand_graph"] = float(imp[HAND_GRAPH].sum() / imp.sum())
        res[name] = r
    return {"metrics": res, "timing": timing}


def run(seeds=SEEDS) -> dict:
    runs = {s: run_seed(s) for s in seeds}
    out = {
        "question": "Do graph-learning features beat hand-built, real-time graph features?",
        "summary": {v: agg([runs[s]["metrics"][v] for s in seeds]) for v in VARIANTS},
        "timing_seed7": runs[seeds[0]]["timing"],
        "per_seed": runs,
    }
    dump(out, "graph")
    return out
