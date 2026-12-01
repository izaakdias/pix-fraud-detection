import numpy as np
import pandas as pd
import pytest

from pixfraud.sim.config import SimConfig
from pixfraud.sim.simulator import DAY, TACTICS, simulate
from pixfraud.studies.drift import cusum
from pixfraud.studies.ieee import add_history
from pixfraud.studies.pu import marked_payments


@pytest.fixture(scope="module")
def tactic_sim():
    cfg = SimConfig(
        seed=5,
        n_customers=2_000,
        n_merchants=200,
        days=20,
        drift_start_day=10,
        tactics_after_drift={t: 1.0 for t in TACTICS},
        attack_scale_after_drift=3.0,
    )
    return simulate(cfg)


def test_tactics_only_where_configured(tactic_sim):
    f = tactic_sim.transactions[tactic_sim.transactions.is_fraud == 1]
    before, after = f[f.ts < 10 * DAY], f[f.ts >= 10 * DAY]
    assert set(before.tactic) == {"baseline"}
    assert set(after.tactic) == set(TACTICS)
    assert set(tactic_sim.transactions[tactic_sim.transactions.is_fraud == 0].tactic) <= {"none"}


def test_slow_tactic_spaces_transfers(tactic_sim):
    f = tactic_sim.transactions
    slow = f[(f.is_fraud == 1) & f.tactic.isin(["slow", "combo"])]
    sizes = slow.groupby("attack_id").size()
    assert sizes.max() <= 2
    gaps = slow.sort_values("ts").groupby("attack_id").ts.diff().dropna()
    assert (gaps >= 30 * 60 - 1).all()


def test_rat_takeover_uses_the_victims_own_phone(tactic_sim):
    tx = tactic_sim.transactions
    legit_devices = tx[tx.is_fraud == 0].groupby("payer_id").device_id.agg(set)
    rat = tx[(tx.typology == "account_takeover") & (tx.tactic == "rat")]
    assert len(rat)
    own = [d in legit_devices.get(p, set()) for p, d in zip(rat.payer_id, rat.device_id)]
    assert np.mean(own) > 0.8  # a few victims may not have paid anyone before the attack


def test_label_propagation_only_uses_reports_known_at_cutoff():
    h = 3600.0
    all_tx = pd.DataFrame(
        {
            "payee_id": [1, 1, 1, 2],
            "ts": [0.0, 2 * h, 50 * h, 1 * h],
            "report_ts": [10 * h, np.inf, np.inf, 100 * h],  # payee 2's report arrives after cutoff
            "payee_key_type": [3, 3, 3, 3],
        }
    )
    at_day = 20 * h / DAY
    m = marked_payments(all_tx, all_tx, at_day, window_h=6)
    # row 1: unreported, 2 h after a known report to the same mule -> relabeled
    # row 2: same payee but 50 h away -> not; row 3: its own report is not known yet -> not
    assert m.tolist() == [False, True, False, False]


def test_card_history_has_no_lookahead():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame(
        {
            "TransactionDT": np.sort(rng.integers(0, 10 * 86_400, n)),
            "TransactionAmt": rng.lognormal(3, 1, n),
            "P_emaildomain": rng.choice(["a", "b", None], n),
            "card1": rng.integers(0, 15, n),
            "card2": 1,
            "card3": 1,
            "card5": 1,
            "addr1": 1,
        }
    )
    full = add_history(df)
    half = add_history(df.iloc[: n // 2].copy())
    cols = [c for c in full.columns if c.startswith("card_")]
    pd.testing.assert_frame_equal(full.iloc[: n // 2][cols], half[cols])


def test_cusum_fires_on_a_step_and_not_on_noise():
    rng = np.random.default_rng(1)
    rows = [
        {"day": d, "n": 10_000, "n_alerts": 50, "alert_rate": 0.005 + rng.normal(0, 0.0003)}
        for d in range(35, 60)
    ]
    assert cusum(rows, "alert_rate") is None
    for r in rows:
        if r["day"] >= 50:
            r["alert_rate"] = 0.0025
    assert cusum(rows, "alert_rate") in (50, 51)
