import pytest

from pixfraud.sim.config import SimConfig
from pixfraud.sim.simulator import simulate


@pytest.fixture(scope="session")
def small_sim():
    return simulate(SimConfig(seed=3, n_customers=2_000, n_merchants=200, days=20, drift_start_day=12))
