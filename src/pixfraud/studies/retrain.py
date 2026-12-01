"""Study 2: how fast does the model recover after the rings change tactics?

The main pipeline trains once, at day 42, and the drift ablation showed recall falling 98% -> 36%
when rings switched to tactics never seen in training. Here the model is retrained on a schedule,
always with the labels as known on the retraining day (late, incomplete MED reports):

  static          one model at day 42 (the main pipeline)
  weekly          days 42, 49, 56
  every_3_days    42, 45, ..., 57
  daily           every day
  daily_mature2   daily, but the last 2 days are dropped (their frauds are not reported yet)
  daily_window21  daily, only the last 21 days (forget old tactics faster)

Each day's payments are scored by the latest model available that morning. Recall is measured at a
daily alert budget of 0.5% of payments, against ground truth.

The second question: in the ablation, recall partly came back at the end of the test window. The
hypothesis was that DICT fraud marks on the new mules piled up. The same static model without the
three report-derived features answers it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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
    metrics,
    ms,
)

SCHEDULES = {
    "static": dict(every=None),
    "weekly": dict(every=7),
    "every_3_days": dict(every=3),
    "daily": dict(every=1),
    "daily_mature2": dict(every=1, maturity=2),
    "daily_window21": dict(every=1, window=21),
}
DATASETS = ("seed7", "seed8", "seed9", "seed7_aged0.0")


def daily_recall(test: pd.DataFrame, score: np.ndarray, budget: float = 0.005) -> list[dict]:
    """Per day: flag the top `budget` share of that day's payments, measure fraud recall."""
    d = np.floor(test.ts / DAY).astype(int).to_numpy()
    y, amt = test.is_fraud.to_numpy(), test.amount.to_numpy()
    out = []
    for k in range(VALID_END, TEST_END):
        m = d == k
        if not m.any():
            continue
        s = score[m]
        thr = np.quantile(s, 1 - budget)
        flag = s >= thr
        yy = y[m]
        out.append(
            {
                "day": k,
                "frauds": int(yy.sum()),
                "recall": float(flag[yy == 1].mean()) if yy.any() else None,
                "value_recall": float((amt[m] * yy * flag).sum() / max((amt[m] * yy).sum(), 1e-9)),
            }
        )
    return out


def _window_recall(days: list[dict], lo: int, hi: int) -> float:
    rows = [r for r in days if lo <= r["day"] < hi and r["frauds"]]
    caught = sum(r["recall"] * r["frauds"] for r in rows)
    return caught / max(sum(r["frauds"] for r in rows), 1)


def score_schedule(df, rounds, every=None, maturity=0, window=None, feats=FEATURES):
    from pixfraud.studies.common import fit_fixed

    d = (df.ts / DAY).to_numpy()
    test_mask = (d >= VALID_END) & (d < TEST_END)
    test = df[test_mask]
    dt = d[test_mask]
    score = np.empty(len(test))
    days = list(range(VALID_END, TEST_END, every)) if every else [VALID_END]
    for i, D in enumerate(days):
        end = days[i + 1] if i + 1 < len(days) else TEST_END
        m = (d < D - maturity) & ((d >= D - window) if window else True)
        tr = df[m]
        y = (tr.report_ts <= D * DAY).to_numpy().astype(int)
        model = fit_fixed(tr, y, rounds, feats=feats)
        sel = (dt >= D) & (dt < end)
        score[sel] = model.predict(test[sel][feats])
    return test, score


def run_dataset(tag: str) -> dict:
    df = load_victims(tag)
    d = (df.ts / DAY).to_numpy()
    tr, va = df[d < TRAIN_END], df[(d >= TRAIN_END) & (d < VALID_END)]
    y = (tr.report_ts <= VALID_END * DAY).to_numpy().astype(int)
    yv = (va.report_ts <= (VALID_END + 7) * DAY).to_numpy().astype(int)
    rounds = fit(tr, y, va, yv).best_iteration or 300

    out: dict = {"rounds": rounds, "schedules": {}}
    for name, kw in SCHEDULES.items():
        test, score = score_schedule(df, rounds, **kw)
        days = daily_recall(test, score)
        out["schedules"][name] = {
            "overall": metrics(test, score),
            "recall_before_drift": _window_recall(days, VALID_END, DRIFT_DAY),
            "recall_after_drift": _window_recall(days, DRIFT_DAY, TEST_END),
            "recall_first_3_days_after_drift": _window_recall(days, DRIFT_DAY, DRIFT_DAY + 3),
            "daily": days,
        }

    # DICT-mark ablation: same static model without the report-derived features
    feats = [f for f in FEATURES if f not in MARK_FEATURES]
    test, score = score_schedule(df, rounds, feats=feats)
    days = daily_recall(test, score)
    out["static_without_marks"] = {
        "overall": metrics(test, score),
        "recall_before_drift": _window_recall(days, VALID_END, DRIFT_DAY),
        "recall_after_drift": _window_recall(days, DRIFT_DAY, TEST_END),
        "daily": days,
    }
    # mechanism: how many post-drift frauds hit a payee that already carried a DICT mark
    f = test[test.is_fraud == 1]
    fd = np.floor(f.ts / DAY).astype(int)
    out["share_of_frauds_to_marked_payee_by_day"] = (
        (f.payee_reports_known > 0).groupby(fd).mean().round(3).to_dict()
    )
    return out


def run(datasets=DATASETS) -> dict:
    res = {t: run_dataset(t) for t in datasets}
    main = [t for t in datasets if "aged" not in t]
    summary = {}
    for name in SCHEDULES:
        summary[name] = {
            k: ms([res[t]["schedules"][name][k] for t in main])
            for k in ["recall_before_drift", "recall_after_drift", "recall_first_3_days_after_drift"]
        }
        summary[name]["pr_auc"] = ms([res[t]["schedules"][name]["overall"]["pr_auc"] for t in main])
    abl = res.get("seed7_aged0.0")
    out = {
        "question": "How fast does the model recover after the rings change tactics?",
        "summary_main_seeds": summary,
        "unseen_tactics_ablation": (
            {
                name: {
                    k: round(abl["schedules"][name][k], 3)
                    for k in ["recall_before_drift", "recall_after_drift", "recall_first_3_days_after_drift"]
                }
                for name in SCHEDULES
            }
            if abl
            else None
        ),
        "per_dataset": res,
    }
    dump(out, "retrain")
    _plot(res)
    return out


def _plot(res: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tag = "seed7_aged0.0" if "seed7_aged0.0" in res else next(iter(res))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    ax = axes[0]
    for name in ["static", "weekly", "daily", "daily_window21"]:
        days = res[tag]["schedules"][name]["daily"]
        ax.plot([r["day"] for r in days], _smooth([r["recall"] for r in days]), marker=".", label=name)
    ax.axvline(DRIFT_DAY, color="gray", ls="--", lw=1)
    ax.set_title("Unseen tactics after day 50: retraining cadence")
    ax.set_xlabel("day")
    ax.set_ylabel("fraud recall at 0.5% daily alerts (3-day avg)")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax = axes[1]
    for name, rec in [
        ("static, with DICT marks", res[tag]["schedules"]["static"]["daily"]),
        ("static, without DICT marks", res[tag]["static_without_marks"]["daily"]),
    ]:
        ax.plot([r["day"] for r in rec], _smooth([r["recall"] for r in rec]), marker=".", label=name)
    ax.axvline(DRIFT_DAY, color="gray", ls="--", lw=1)
    ax.set_title("DICT marks help mid-window; the late rise is the mule mix", fontsize=10)
    ax.set_xlabel("day")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REP / "retrain_cadence.png", dpi=150)


def _smooth(v, k=3):
    v = np.array([np.nan if x is None else x for x in v], dtype=float)
    out = np.full_like(v, np.nan)
    for i in range(len(v)):
        w = v[max(0, i - k + 1) : i + 1]
        out[i] = np.nanmean(w) if np.isfinite(w).any() else np.nan
    return out
