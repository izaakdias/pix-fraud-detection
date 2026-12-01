"""Study 1: can we learn from frauds that are never reported?

Delayed and missing MED reports cost ~7 points of PR-AUC (0.86 vs 0.93 oracle), almost all from
frauds that never get reported. Those frauds sit in the training set labeled legit. Two ways to
recover them, both using only information available at the cutoff:

  dict_propagation  An unreported payment to an account that carries a DICT fraud mark by the
                    cutoff, close in time to a reported payment to that same account, is relabeled
                    fraud. Mules serve several victims in a short window, so one victim's report
                    tells us about the others. Merchants (CNPJ keys) are excluded: a false dispute
                    against a shop must not taint all its customers.
  elkan_noto        Classic positive-unlabeled correction (Elkan & Noto, 2008): estimate
                    c = P(reported | fraud) on validation and re-weight each unlabeled row as a
                    fractional positive with weight (1-c)/c * g/(1-g), g from out-of-fold scores.
  both              propagation, then Elkan-Noto on what is still unlabeled.

Every variant is scored on test ground truth, and the share of the matured->oracle gap it closes
is reported per seed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pixfraud.studies.common import (
    CUTOFF,
    DATA,
    DAY,
    FEATURES,
    SEEDS,
    TRAIN_END,
    VALID_END,
    agg,
    dump,
    fit,
    fit_fixed,
    metrics,
    victim_rows,
)

WINDOWS_H = (3.0, 6.0, 12.0, 24.0, 72.0)  # chosen on validation, never on test
CNPJ = 4


def marked_payments(all_tx: pd.DataFrame, rows: pd.DataFrame, at_day: float, window_h: float) -> np.ndarray:
    """For each row: is it unreported at `at_day`, but sent to a non-merchant account that has a
    report known by `at_day`, within `window_h` of one of that account's reported payments?"""
    known = all_tx[all_tx.report_ts <= at_day * DAY]
    rep_times = known.groupby("payee_id").ts.apply(lambda s: np.sort(s.to_numpy()))
    out = np.zeros(len(rows), dtype=bool)
    cand = (
        (rows.report_ts > at_day * DAY).to_numpy()
        & rows.payee_id.isin(rep_times.index).to_numpy()
        & (rows.payee_key_type != CNPJ).to_numpy()
    )
    idx = np.flatnonzero(cand)
    payees, ts = rows.payee_id.to_numpy(), rows.ts.to_numpy()
    for i in idx:
        t = rep_times[payees[i]]
        j = np.searchsorted(t, ts[i])
        near = min(abs(ts[i] - t[j]) if j < len(t) else np.inf, abs(ts[i] - t[j - 1]) if j else np.inf)
        out[i] = near <= window_h * 3600
    return out


def _oof(tr: pd.DataFrame, y: np.ndarray, rounds: int, k: int = 3) -> np.ndarray:
    """Out-of-fold scores over contiguous time blocks."""
    g = np.empty(len(tr))
    folds = np.array_split(np.arange(len(tr)), k)
    for f in folds:
        mask = np.ones(len(tr), dtype=bool)
        mask[f] = False
        g[f] = fit_fixed(tr[mask], y[mask], rounds).predict(tr.iloc[f][FEATURES])
    return g


def elkan_noto_rows(tr, y, g, c):
    """Unlabeled rows become a positive copy (weight w) and a negative copy (weight 1-w)."""
    g = np.clip(g, 1e-6, 1 - 1e-6)
    w = np.clip((1 - c) / c * g / (1 - g), 0, 1)
    unl = y == 0
    tr2 = pd.concat([tr, tr[unl]], ignore_index=True)
    y2 = np.concatenate([y, np.ones(unl.sum(), dtype=int)])
    w2 = np.concatenate([np.where(unl, 1 - w, 1.0), w[unl]])
    return tr2, y2, w2


def run_seed(seed: int) -> dict:
    all_tx = pd.read_parquet(DATA / "processed" / f"features_seed{seed}.parquet")
    df = victim_rows(all_tx)
    d = (df.ts / DAY).to_numpy()
    tr, va, te = df[d < TRAIN_END], df[(d >= TRAIN_END) & (d < VALID_END)], df[d >= VALID_END]
    y_known = (tr.report_ts <= CUTOFF * DAY).to_numpy().astype(int)
    yv_known = (va.report_ts <= (VALID_END + 7) * DAY).to_numpy().astype(int)

    res: dict = {}
    base = fit(tr, y_known, va, yv_known)
    rounds = base.best_iteration or 300
    res["matured"] = metrics(te, base.predict(te[FEATURES]))
    oracle = fit(tr, tr.is_fraud.to_numpy(), va, va.is_fraud.to_numpy())
    res["oracle"] = metrics(te, oracle.predict(te[FEATURES]))

    # --- DICT-mark propagation: the window is picked by validation AP on reported labels
    from sklearn.metrics import average_precision_score

    truth = tr.is_fraud.to_numpy() == 1
    sweep, best = [], None
    for w in WINDOWS_H:
        p = marked_payments(all_tx, tr, CUTOFF, w)
        pv = marked_payments(all_tx, va, VALID_END + 7, w)
        m = fit(tr, y_known | p, va, yv_known | pv)
        val_ap = float(average_precision_score(yv_known, m.predict(va[FEATURES])))
        row = {
            "window_h": w,
            "valid_ap_reported_labels": val_ap,
            "label_precision": float(truth[p].mean()) if p.any() else float("nan"),
            "frauds_recovered": int((p & truth).sum()),
            "test_pr_auc": metrics(te, m.predict(te[FEATURES]))["pr_auc"],
        }
        sweep.append(row)
        if best is None or val_ap > best[0]:
            best = (val_ap, w, p, pv, m)
    _, w_best, prop, prop_v, m_best = best
    y_prop, yv_prop = y_known | prop, yv_known | prop_v
    label_info = {
        "window_h_chosen": w_best,
        "train_frauds": int(truth.sum()),
        "known_at_cutoff": int((y_known & truth).sum()),
        "recovered_by_propagation": int((prop & truth).sum()),
        "propagation_false_positives": int((prop & ~truth).sum()),
        "propagation_precision": float(truth[prop].mean()) if prop.any() else float("nan"),
        "label_coverage_before": float(y_known[truth].mean()),
        "label_coverage_after": float(y_prop[truth].mean()),
    }
    res["dict_propagation"] = metrics(te, m_best.predict(te[FEATURES]))

    # --- Elkan-Noto
    g_va = base.predict(va[FEATURES])
    c = float(g_va[yv_known == 1].mean())
    label_info["elkan_noto_c_estimate"] = c
    label_info["true_report_rate_train"] = float(y_known[truth].mean())
    g_tr = _oof(tr, y_known, rounds)
    tr2, y2, w2 = elkan_noto_rows(tr, y_known, g_tr, c)
    m = fit_fixed(tr2, y2, rounds, weight=w2)
    res["elkan_noto"] = metrics(te, m.predict(te[FEATURES]))

    # --- both
    g_tr = _oof(tr, y_prop, rounds)
    c2 = float(fit(tr, y_prop, va, yv_prop).predict(va[FEATURES])[yv_prop == 1].mean())
    tr2, y2, w2 = elkan_noto_rows(tr, y_prop, g_tr, c2)
    m = fit_fixed(tr2, y2, rounds, weight=w2)
    res["both"] = metrics(te, m.predict(te[FEATURES]))

    lo, hi = res["matured"]["pr_auc"], res["oracle"]["pr_auc"]
    gap = {k: (v["pr_auc"] - lo) / (hi - lo) for k, v in res.items() if k not in ("matured", "oracle")}
    return {"metrics": res, "gap_closed": gap, "labels": label_info, "window_sweep": sweep}


def run(seeds=SEEDS) -> dict:
    runs = {s: run_seed(s) for s in seeds}
    variants = list(runs[seeds[0]]["metrics"])
    out = {
        "question": "Can we learn from frauds that are never reported?",
        "per_seed": runs,
        "summary": {v: agg([runs[s]["metrics"][v] for s in seeds]) for v in variants},
        "gap_closed": {
            v: agg([{"pr_auc_gap_closed": runs[s]["gap_closed"][v]} for s in seeds])["pr_auc_gap_closed"]
            for v in runs[seeds[0]]["gap_closed"]
        },
        "labels": {k: agg([{k: runs[s]["labels"][k]} for s in seeds])[k] for k in runs[seeds[0]]["labels"]},
    }
    dump(out, "pu")
    return out
