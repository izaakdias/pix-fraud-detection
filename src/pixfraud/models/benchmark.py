"""The same modeling recipe on real fraud labels: ULB credit card dataset (OpenML 1597).

284,807 European card transactions over two days, 492 frauds (0.17%). Features V1..V28 are PCA
components, so there is no feature engineering to do here. The point is to check, on real labels,
the parts of the method that do not depend on the simulator: time-ordered splits, PR-AUC over
ROC-AUC, alert-budget recall, and cost-sensitive training weighted by the amount at risk.
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _metrics(y: np.ndarray, amt: np.ndarray, s: np.ndarray, budget: float = 0.005) -> dict:
    k = int(budget * len(y))
    top = np.argsort(-s)[:k]
    return {
        "pr_auc": round(float(average_precision_score(y, s)), 4),
        "roc_auc": round(float(roc_auc_score(y, s)), 4),
        "recall_at_0.5pct_alerts": round(float(y[top].sum() / y.sum()), 4),
        "value_recall_at_0.5pct_alerts": round(float((amt * y)[top].sum() / (amt * y).sum()), 4),
    }


def run_ulb(path: Path, seeds: tuple[int, ...] = (1, 2, 3)) -> dict:
    # OpenML drops the Time column, but rows keep the original CSV order, which is chronological
    df = pd.read_parquet(path).reset_index(drop=True)
    df["Class"] = df["Class"].astype(int)
    feats = [c for c in df.columns if c.startswith("V")] + ["Amount"]
    n = len(df)
    tr, va, te = df.iloc[: int(0.7 * n)], df.iloc[int(0.7 * n) : int(0.8 * n)], df.iloc[int(0.8 * n) :]
    y_te, a_te = te.Class.to_numpy(), te.Amount.to_numpy()
    out: dict = {
        "dataset": "ULB credit card fraud (OpenML 1597), chronological 70/10/20 split (row order = time)",
        "rows": {"train": len(tr), "valid": len(va), "test": len(te)},
        "test_frauds": int(y_te.sum()),
    }

    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
    lr.fit(tr[feats], tr.Class)
    out["logistic_regression"] = _metrics(y_te, a_te, lr.predict_proba(te[feats])[:, 1])

    def lgbm(weight: np.ndarray | None, seed: int) -> np.ndarray:
        params = {
            "objective": "binary",
            "learning_rate": 0.03,
            "num_leaves": 15,
            "min_child_samples": 40,
            "feature_fraction": 0.7,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 5.0,
            "metric": "average_precision",
            "verbose": -1,
            "seed": seed,
            "num_threads": 4,
        }
        dtr = lgb.Dataset(tr[feats], tr.Class, weight=weight)
        dva = lgb.Dataset(va[feats], va.Class, reference=dtr)
        m = lgb.train(params, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(200, verbose=False)])
        return m.predict(te[feats])

    # cost-sensitive: a fraud's weight grows with the amount at risk (log-damped)
    w = np.where(tr.Class == 1, 1 + np.log1p(tr.Amount.to_numpy()), 1.0)
    for name, weight in [("lightgbm", None), ("lightgbm_amount_weighted", w)]:
        runs = [_metrics(y_te, a_te, lgbm(weight, s)) for s in seeds]
        out[name] = {
            k: {
                "mean": round(float(np.mean([r[k] for r in runs])), 4),
                "std": round(float(np.std([r[k] for r in runs])), 4),
            }
            for k in runs[0]
        }
    return out
