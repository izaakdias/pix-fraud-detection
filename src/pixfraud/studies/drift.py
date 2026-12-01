"""Study 3: a label-free drift detector, measured.

Labels arrive days to weeks late, so a production fraud team has to notice a tactic change from the
scores and features alone. The main pipeline saw score PSI stay flat (~0.002) while recall collapsed,
and the alert rate drop. Here that observation becomes a detector with a measured delay and a
measured false-alarm rate.

Daily signals, all computable on the day without labels:
  alert_rate               share of payments above the alert threshold (0.5% budget on validation)
  score_psi                PSI of the day's scores vs validation
  alert_share_fresh_key    share of alerts sent to keys created < 7 days ago
  alert_share_young_acct   share of alerts sent to accounts opened < 30 days ago
  alert_share_other_bank   share of alerts to other banks' accounts
  adv_auc_all              adversarial validation: can a classifier tell the day from validation?
  adv_auc_stationary       same, without features that trend with calendar time

And one signal that needs labels, but only the fast ones:
  early_label_recall       recall on the frauds of the last 3 days that were already reported by
                           this morning (MED claims arrive ~30 h after the fact, median)

A two-sided CUSUM (k=0.5, h=5, in reference standard deviations) runs on each signal. The reference
is the validation week, days 35-41. Rate signals use the binomial standard deviation for the day's
volume, so a quiet Sunday does not look like drift.

Worlds: 3 seeds with the standard drift (rings change mix at day 50, recall barely moves), the
unseen-tactics ablation (recall collapses), and 3 control seeds where nothing changes. In the control
worlds every alarm is false.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pixfraud.models.monitor import psi
from pixfraud.studies.common import (
    DAY,
    DRIFT_DAY,
    FEATURES,
    MARK_FEATURES,
    REP,
    TEST_END,
    TRAIN_END,
    VALID_END,
    dump,
    fit,
    load_victims,
)

DRIFT_WORLDS = ("seed7", "seed8", "seed9")
HARD_DRIFT_WORLDS = ("seed7_aged0.0",)
CONTROL_WORLDS = ("seed7_nodrift", "seed8_nodrift", "seed9_nodrift")

# features that move with calendar time whether or not anything changed: history counts and ages
TRENDING = [
    "payer_hist_n",
    "payee_in_n_total",
    "payee_key_age_d_log",
    "payee_account_age_d_log",
    "device_age_for_payer_h_log",
    "payer_n_devices",
    *MARK_FEATURES,
]
STATIONARY = [f for f in FEATURES if f not in TRENDING]
RATE_SIGNALS = (
    "alert_rate",
    "alert_share_fresh_key",
    "alert_share_young_acct",
    "alert_share_other_bank",
    "early_label_recall",
)
K, H = 0.5, 5.0


def _adv_auc(ref: pd.DataFrame, cur: pd.DataFrame, feats: list[str], seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    r = ref.iloc[rng.choice(len(ref), min(len(ref), 3 * len(cur)), replace=False)]
    X = pd.concat([r[feats], cur[feats]], ignore_index=True)
    y = np.r_[np.zeros(len(r)), np.ones(len(cur))]
    folds = rng.integers(0, 3, len(y))
    s = np.empty(len(y))
    for f in range(3):
        tr, te = folds != f, folds == f
        m = lgb.train(
            {"objective": "binary", "num_leaves": 15, "learning_rate": 0.1, "verbose": -1, "num_threads": 4},
            lgb.Dataset(X[tr], y[tr]),
            60,
        )
        s[te] = m.predict(X[te])
    return float(roc_auc_score(y, s))


def daily_signals(df: pd.DataFrame, score: np.ndarray, ref: pd.DataFrame, ref_score: np.ndarray, thr: float):
    d = np.floor(df.ts / DAY).astype(int).to_numpy()
    rep_ts = df.report_ts.to_numpy()
    flag_all = score >= thr
    rows = []
    for k in range(TRAIN_END, TEST_END):
        early = (d >= k - 3) & (d < k) & (rep_ts < k * DAY)
        m = d == k
        cur, s = df[m], score[m]
        a = s >= thr
        al = cur[a]
        fraud = cur.is_fraud.to_numpy() == 1
        rows.append(
            {
                "day": k,
                "n": int(m.sum()),
                "n_alerts": int(a.sum()),
                "alert_rate": float(a.mean()),
                "score_psi": psi(ref_score, s),
                "alert_share_fresh_key": float((al.payee_key_age_d_log < np.log1p(7)).mean())
                if a.any()
                else 0,
                "alert_share_young_acct": float((al.payee_account_age_d_log < np.log1p(30)).mean())
                if a.any()
                else 0,
                "alert_share_other_bank": float((al.payee_same_bank == 0).mean()) if a.any() else 0,
                "adv_auc_all": _adv_auc(ref, cur, FEATURES, k),
                "adv_auc_stationary": _adv_auc(ref, cur, STATIONARY, k),
                "early_label_recall": float(flag_all[early].mean()) if early.any() else 1.0,
                "n_early_labels": int(early.sum()),
                # ground truth, only for scoring the detector
                "recall_truth": float(a[fraud].mean()) if fraud.any() else None,
            }
        )
    return rows


def cusum(rows: list[dict], signal: str) -> int | None:
    """First day >= VALID_END where a two-sided CUSUM on `signal` crosses H, or None."""
    ref = [r for r in rows if r["day"] < VALID_END]
    mu = float(np.mean([r[signal] for r in ref]))
    sd_emp = float(np.std([r[signal] for r in ref], ddof=1))
    hi = lo = 0.0
    for r in rows:
        if r["day"] < VALID_END:
            continue
        if signal in RATE_SIGNALS:
            n = {"alert_rate": r["n"], "early_label_recall": r.get("n_early_labels", 1)}.get(
                signal, r["n_alerts"]
            )
            n = max(n, 1)
            sd = max(np.sqrt(max(mu * (1 - mu), 1e-6) / n), sd_emp)
        else:
            sd = max(sd_emp, 1e-3)
        z = (r[signal] - mu) / sd
        hi, lo = max(0.0, hi + z - K), max(0.0, lo - z - K)
        if hi > H or lo > H:
            return r["day"]
    return None


def run_world(tag: str) -> dict:
    df = load_victims(tag)
    d = (df.ts / DAY).to_numpy()
    tr, va = df[d < TRAIN_END], df[(d >= TRAIN_END) & (d < VALID_END)]
    y = (tr.report_ts <= VALID_END * DAY).to_numpy().astype(int)
    yv = (va.report_ts <= (VALID_END + 7) * DAY).to_numpy().astype(int)
    model = fit(tr, y, va, yv)
    mon = df[d >= TRAIN_END]
    score = model.predict(mon[FEATURES])
    ref_score = model.predict(va[FEATURES])
    thr = float(np.quantile(ref_score, 0.995))
    rows = daily_signals(mon, score, va, ref_score, thr)
    signals = ["alert_rate", "score_psi", *RATE_SIGNALS[1:], "adv_auc_all", "adv_auc_stationary"]
    return {"daily": rows, "first_alarm": {s: cusum(rows, s) for s in signals}}


def _score_detector(res: dict, signals: list[str]) -> dict:
    out = {}
    for s in signals:
        delays, false_pre, ctrl = [], 0, 0
        for t in DRIFT_WORLDS + HARD_DRIFT_WORLDS:
            a = res[t]["first_alarm"][s]
            if a is not None and a < DRIFT_DAY:
                false_pre += 1
            elif a is not None:
                delays.append(a - DRIFT_DAY)
        for t in CONTROL_WORLDS:
            ctrl += res[t]["first_alarm"][s] is not None
        out[s] = {
            "detected_drift_worlds": f"{len(delays)}/{len(DRIFT_WORLDS + HARD_DRIFT_WORLDS)}",
            "delay_days": delays,
            "alarm_before_drift": false_pre,
            "false_alarms_in_control_worlds": f"{ctrl}/{len(CONTROL_WORLDS)}",
            "hard_drift_alarm_day": res[HARD_DRIFT_WORLDS[0]]["first_alarm"][s],
        }
    return out


def run() -> dict:
    res = {t: run_world(t) for t in DRIFT_WORLDS + HARD_DRIFT_WORLDS + CONTROL_WORLDS}
    signals = list(res[DRIFT_WORLDS[0]]["first_alarm"])
    out = {
        "question": "Can we detect a tactic change without labels, and how fast?",
        "cusum": {"k": K, "h": H, "reference_days": [TRAIN_END, VALID_END - 1]},
        "detector": _score_detector(res, signals),
        "per_world": res,
    }
    dump(out, "drift")
    _plot(res)
    return out


def _plot(res: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    groups = [
        ("unseen tactics (seed 7)", "seed7_aged0.0", "C3"),
        ("standard drift (seed 7)", "seed7", "C0"),
        ("no drift (seed 7)", "seed7_nodrift", "C2"),
    ]
    for label, t, c in groups:
        rows = res[t]["daily"]
        days = [r["day"] for r in rows]
        axes[0].plot(days, [100 * r["alert_rate"] for r in rows], color=c, marker=".", label=label)
        axes[1].plot(days, [r["score_psi"] for r in rows], color=c, marker=".", label=label)
        axes[2].plot(days, [r["recall_truth"] for r in rows], color=c, marker=".", label=label)
        if t == "seed7_aged0.0":
            axes[2].plot(
                days,
                [r["early_label_recall"] for r in rows],
                color=c,
                ls=":",
                label="early reports only (unseen)",
            )
    for ax, title in zip(
        axes,
        [
            "alert rate (%) — no labels needed",
            "score PSI — no labels needed",
            "recall: truth vs fast MED reports",
        ],
    ):
        ax.axvline(DRIFT_DAY, color="gray", ls="--", lw=1)
        ax.axvspan(TRAIN_END, VALID_END, color="gray", alpha=0.1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("day")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(REP / "drift_detector.png", dpi=150)
