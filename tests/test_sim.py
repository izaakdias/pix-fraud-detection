import numpy as np

from pixfraud.sim.config import SimConfig
from pixfraud.sim.simulator import FRAUD_TYPES, simulate


def test_deterministic_with_seed():
    cfg = SimConfig(seed=11, n_customers=500, n_merchants=50, days=5)
    a, b = simulate(cfg).transactions, simulate(cfg).transactions
    assert a.equals(b)


def test_every_typology_appears(small_sim):
    seen = set(small_sim.transactions.typology)
    assert set(FRAUD_TYPES) <= seen and "legit" in seen


def test_no_payment_to_a_key_before_it_exists(small_sim):
    tx = small_sim.transactions.merge(
        small_sim.keys[["key", "created_ts"]], left_on="payee_key", right_on="key"
    )
    assert (tx.ts >= tx.created_ts).all()


def test_no_payment_before_payer_account_opens(small_sim):
    acc = small_sim.accounts.set_index("account_id").created_ts
    tx = small_sim.transactions
    assert (tx.ts >= tx.payer_id.map(acc)).all()


def test_label_is_the_process_not_a_feature(small_sim):
    tx = small_sim.transactions
    # fraud is exactly "a ring caused it"; laundering hops are not victim payments
    assert set(tx.loc[tx.is_fraud == 1, "typology"]) <= set(FRAUD_TYPES)
    assert (tx.loc[tx.typology == "legit", "is_fraud"] == 0).all()


def test_reports_arrive_after_the_payment_and_not_all_frauds_are_reported(small_sim):
    tx = small_sim.transactions.set_index("tx_id")
    rep = small_sim.reports
    assert (rep.report_ts.to_numpy() > tx.loc[rep.tx_id, "ts"].to_numpy()).all()
    fraud_ids = set(tx.index[tx.is_fraud == 1])
    coverage = len(fraud_ids & set(rep.tx_id)) / len(fraud_ids)
    assert 0.4 < coverage < 0.95


def test_night_limit_respected_for_p2p(small_sim):
    tx = small_sim.transactions
    acc = small_sim.accounts.set_index("account_id")
    hour = (tx.ts % 86_400) / 3_600
    night = (hour >= 20) | (hour < 6)
    p2p = tx.channel == "key"
    limit = tx.payer_id.map(acc.night_limit)
    cust = tx.payer_id.map(acc.kind) == "customer"
    assert np.all(tx.amount[night & p2p & cust] <= limit[night & p2p & cust] + 0.01)
