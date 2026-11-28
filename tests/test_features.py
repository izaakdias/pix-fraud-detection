import math

import numpy as np

from pixfraud.features.build import build_features
from pixfraud.features.online import FEATURES, FeatureState
from pixfraud.sim.simulator import SimOutput

DAY = 86_400.0


def _state(own=None):
    keys = {"evp:1": (10, 3, 0.0), "cpf:2": (20, 0, -100 * DAY)}
    return FeatureState(keys, {10: -1 * DAY, 20: -500 * DAY, 1: -900 * DAY}, own)


def f(vec, name):
    return vec[FEATURES.index(name)]


def test_no_future_leakage(small_sim):
    """Features of the first half must not change when the second half of the stream exists."""
    full, _ = build_features(small_sim)
    cut = small_sim.transactions.ts.quantile(0.5)
    tx = small_sim.transactions
    half = SimOutput(
        accounts=small_sim.accounts,
        keys=small_sim.keys,
        transactions=tx[tx.ts < cut].reset_index(drop=True),
        reports=small_sim.reports,
        config=small_sim.config,
    )
    part, _ = build_features(half)
    a = full.loc[full.ts < cut, FEATURES].to_numpy()
    b = part[FEATURES].to_numpy()
    assert np.allclose(np.nan_to_num(a, nan=-7), np.nan_to_num(b, nan=-7))


def test_report_counts_only_after_it_arrives():
    s = _state()
    s.update(1, 100.0, 1, "evp:1", 500.0, 77)
    assert f(s.features(200.0, 1, "evp:1", 50.0, 77, "key"), "payee_reports_known") == 0
    s.apply_report(1)
    assert f(s.features(300.0, 1, "evp:1", 50.0, 77, "key"), "payee_reports_known") == 1
    assert f(s.features(300.0, 1, "evp:1", 50.0, 77, "key"), "device_reported_payers") == 1


def test_new_payee_and_new_device_flags():
    s = _state()
    x = s.features(10.0, 1, "cpf:2", 100.0, 5, "key")
    assert f(x, "payee_new_for_payer") == 1 and f(x, "device_new_for_payer") == 1
    s.update(1, 10.0, 1, "cpf:2", 100.0, 5)
    x = s.features(20.0, 1, "cpf:2", 100.0, 5, "key")
    assert f(x, "payee_new_for_payer") == 0 and f(x, "device_new_for_payer") == 0


def test_other_bank_payee_is_only_seen_through_dict():
    s = _state(own={1, 20})
    s.update(1, 10.0, 1, "evp:1", 100.0, 5)
    x = s.features(20.0, 1, "evp:1", 100.0, 5, "key")
    assert math.isnan(f(x, "payee_in_payers_24h")) and math.isnan(f(x, "payee_passthrough_24h"))
    assert f(x, "payee_same_bank") == 0
    assert f(x, "payee_key_age_d_log") >= 0  # DICT still tells the key age
    y = s.features(20.0, 1, "cpf:2", 100.0, 5, "key")
    assert f(y, "payee_same_bank") == 1 and not math.isnan(f(y, "payee_in_payers_24h"))


def test_passthrough_is_bounded():
    s = _state()
    s.update(1, 10.0, 1, "evp:1", 1000.0, 5)  # account 10 receives
    s.update(2, 20.0, 10, "cpf:2", 990.0, 9)  # and forwards almost all of it
    x = s.features(30.0, 1, "evp:1", 100.0, 5, "key")
    assert 0.9 < f(x, "payee_passthrough_24h") <= 5.0
