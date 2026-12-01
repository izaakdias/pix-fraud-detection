"""Shared helpers for the studies: loading cached features, fitting, metrics, aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from pixfraud.features.online import FEATURES
from pixfraud.models.train import CUTOFF, DRIFT_DAY, PARAMS, TEST_END, TRAIN_END, VALID_END, victim_rows

DAY = 86_400.0
DATA, REP = Path("data"), Path("reports")
SEEDS = (7, 8, 9)
ALERT_BUDGET = 0.005

# Features that exist only because MED reports are shared through DICT marks (or our own claims)
MARK_FEATURES = ["payee_reports_known", "payee_device_neighbors_reported", "device_reported_payers"]

__all__ = [
    "CUTOFF",
    "DAY",
    "DRIFT_DAY",
    "FEATURES",
    "MARK_FEATURES",
    "SEEDS",
    "TEST_END",
    "TRAIN_END",
    "VALID_END",
    "day",
    "dump",
    "fit",
    "fit_fixed",
    "load_victims",
    "metrics",
    "ms",
]


def load_victims(tag: str) -> pd.DataFrame:
    """Our bank's customers' outgoing payments, from a cached pipeline run (e.g. 'seed7')."""
    return victim_rows(pd.read_parquet(DATA / "processed" / f"features_{tag}.parquet"))


def day(df: pd.DataFrame) -> np.ndarray:
    return (df.ts / DAY).to_numpy()


def _ds(df, y, feats, weight=None, reference=None):
    cat = ["payee_key_type"] if "payee_key_type" in feats else "auto"
    return lgb.Dataset(
        df[feats], y, weight=weight, categorical_feature=cat, reference=reference, free_raw_data=False
    )


def fit(tr, y, va, yv, feats=FEATURES, weight=None, seed=7, rounds=2000):
    """LightGBM with early stopping on validation average precision (the main pipeline recipe)."""
    dtr = _ds(tr, y, feats, weight)
    dva = _ds(va, yv, feats, reference=dtr)
    return lgb.train(
        {**PARAMS, "seed": seed, "metric": "average_precision"},
        dtr,
        rounds,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )


def fit_fixed(tr, y, rounds, feats=FEATURES, weight=None, seed=7):
    return lgb.train({**PARAMS, "seed": seed}, _ds(tr, y, feats, weight), rounds)


def metrics(df: pd.DataFrame, score: np.ndarray, budget: float = ALERT_BUDGET) -> dict:
    from sklearn.metrics import average_precision_score

    y = df.is_fraud.to_numpy()
    amt = df.amount.to_numpy()
    top = np.argsort(-score)[: max(int(budget * len(df)), 1)]
    return {
        "pr_auc": float(average_precision_score(y, score)) if y.any() else float("nan"),
        "recall_at_0.5pct_alerts": float(y[top].sum() / max(y.sum(), 1)),
        "value_recall_at_0.5pct_alerts": float((amt * y)[top].sum() / max((amt * y).sum(), 1e-9)),
    }


def ms(vals) -> dict:
    v = [x for x in vals if x == x]
    return {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)}


def agg(runs: list[dict]) -> dict:
    """Mean/std across seeds for a list of flat {metric: value} dicts."""
    return {k: ms([r[k] for r in runs]) for k in runs[0]}


def dump(obj, name: str) -> Path:
    REP.mkdir(exist_ok=True)
    p = REP / f"study_{name}.json"
    p.write_text(json.dumps(obj, indent=2, default=float))
    return p
