import numpy as np
import pandas as pd

from pixfraud.models.decision import Costs, evaluate_policy, tune_policy
from pixfraud.models.monitor import psi


def _df():
    return pd.DataFrame(
        {
            "amount": [1000.0, 1000.0, 50.0, 50.0, 50.0],
            "typology": ["account_takeover", "social_engineering", "legit", "legit", "legit"],
            "is_fraud": [1, 1, 0, 0, 0],
        }
    )


def test_step_up_stops_ato_but_rarely_social_engineering():
    c = Costs()
    r = evaluate_policy(_df(), np.array([0.5, 0.5, 0.0, 0.0, 0.0]), t_step=0.4, t_block=0.9, costs=c)
    expected = 900 * c.stepup_stops["account_takeover"] + 900 * c.stepup_stops["social_engineering"]
    assert abs(r["saved_brl"] - expected) < 1e-6
    assert r["friction_cost_brl"] == 0


def test_blocking_legit_costs_money():
    c = Costs()
    r = evaluate_policy(_df(), np.ones(5), t_step=0.5, t_block=0.5, costs=c)
    assert r["friction_cost_brl"] == 3 * c.block_legit_brl
    assert r["share_of_loss_prevented"] == 1.0


def test_tuning_respects_friction_cap():
    rng = np.random.default_rng(0)
    n = 5000
    df = pd.DataFrame({"amount": rng.lognormal(4, 1, n), "typology": "legit", "is_fraud": 0})
    df.loc[:20, ["typology", "is_fraud"]] = ["social_engineering", 1]
    score = np.where(df.is_fraud == 1, rng.uniform(0.5, 1, n), rng.uniform(0, 0.6, n))
    best = tune_policy(df, score, Costs(), max_blocked_per_1k=1.0)
    assert best["legit_blocked_per_1k"] <= 1.0


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 20_000)
    assert psi(a, rng.normal(0, 1, 20_000)) < 0.02
    assert psi(a, rng.normal(1, 1, 20_000)) > 0.2
