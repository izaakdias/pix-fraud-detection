"""Production-style monitoring: what you can see without labels, and what labels tell you later."""

from __future__ import annotations

import numpy as np
import pandas as pd

DAY = 86_400.0


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index over quantile bins of the reference distribution."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    e = np.histogram(np.clip(expected, edges[0], edges[-1]), edges)[0] / len(expected)
    a = np.histogram(np.clip(actual, edges[0], edges[-1]), edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def weekly_report(
    ref: pd.DataFrame,
    ref_score: np.ndarray,
    test: pd.DataFrame,
    score: np.ndarray,
    t_alert: float,
    features: list[str],
) -> list[dict]:
    """Per 5-day window: label-free signals (alert rate, score PSI, top feature PSI) next to the
    ground-truth recall you only learn weeks later."""
    out = []
    day = (test.ts / DAY).to_numpy()
    for start in range(int(day.min()), int(np.ceil(day.max())), 5):
        m = (day >= start) & (day < start + 5)
        if m.sum() == 0:
            continue
        w, s = test[m], score[m]
        fraud = w.is_fraud.to_numpy() == 1
        out.append(
            {
                "days": f"{start}-{start + 5}",
                "alert_rate_pct": round(100 * float((s >= t_alert).mean()), 3),
                "score_psi": round(psi(ref_score, s), 3),
                "max_feature_psi": round(
                    max(psi(ref[f].fillna(-9).to_numpy(), w[f].fillna(-9).to_numpy()) for f in features), 3
                ),
                "recall_truth": round(float((s[fraud] >= t_alert).mean()), 3) if fraud.any() else None,
                "frauds": int(fraud.sum()),
            }
        )
    return out
