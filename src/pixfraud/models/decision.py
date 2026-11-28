"""Cost-based decision policy: approve, step-up (extra authentication), or block.

Step-up is not equally effective against every scam. Biometrics stop a fraudster on a stolen
session, but in social engineering the victim is the one authenticating, so step-up rarely helps.
The policy is tuned on money, not on AUC.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Costs:
    friction_brl: float = 1.0  # a legit customer goes through step-up
    block_legit_brl: float = 15.0  # support call + churn risk when a good payment is blocked
    med_recovery: float = 0.10  # share of a fraud loss recovered later through MED
    stepup_stops: dict[str, float] = field(
        default_factory=lambda: {
            "account_takeover": 0.90,
            "social_engineering": 0.20,
            "fake_relative": 0.40,  # warning "this key was created 2 days ago" helps sometimes
            "qr_tamper": 0.50,
        }
    )


def evaluate_policy(df: pd.DataFrame, score: np.ndarray, t_step: float, t_block: float, costs: Costs) -> dict:
    """df needs: amount, typology, is_fraud (ground truth). Returns money and friction numbers."""
    fraud = df.is_fraud.to_numpy() == 1
    amt = df.amount.to_numpy()
    loss_if_passed = amt * (1 - costs.med_recovery)
    block = score >= t_block
    step = (score >= t_step) & ~block
    stop = np.array([costs.stepup_stops.get(t, 0.0) for t in df.typology])

    fraud_total = loss_if_passed[fraud].sum()
    saved = loss_if_passed[fraud & block].sum() + (loss_if_passed * stop)[fraud & step].sum()
    friction = costs.friction_brl * (step & ~fraud).sum() + costs.block_legit_brl * (block & ~fraud).sum()
    n_legit = (~fraud).sum()
    return {
        "fraud_loss_total_brl": float(fraud_total),
        "saved_brl": float(saved),
        "friction_cost_brl": float(friction),
        "net_brl": float(saved - friction),
        "share_of_loss_prevented": float(saved / fraud_total) if fraud_total else 0.0,
        "legit_stepped_per_1k": float(1000 * (step & ~fraud).sum() / n_legit),
        "legit_blocked_per_1k": float(1000 * (block & ~fraud).sum() / n_legit),
        "t_step": float(t_step),
        "t_block": float(t_block),
    }


def tune_policy(df: pd.DataFrame, score: np.ndarray, costs: Costs, max_blocked_per_1k: float = 2.0) -> dict:
    """Grid-search two thresholds on score quantiles, maximizing net R$ under a friction cap."""
    qs = np.quantile(score, [0.90, 0.95, 0.97, 0.98, 0.99, 0.993, 0.995, 0.997, 0.998, 0.999, 0.9995, 0.9999])
    grid = np.unique(np.concatenate([qs, [1.01]]))
    best = None
    for tb in grid:
        for ts in grid[grid <= tb]:
            r = evaluate_policy(df, score, ts, tb, costs)
            if r["legit_blocked_per_1k"] > max_blocked_per_1k:
                continue
            if best is None or r["net_brl"] > best["net_brl"]:
                best = r
    return best
