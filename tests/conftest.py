import numpy as np
import pytest

from absmodel import (AutoLoan, FixedMortgage, LoanPool, ScenarioConfig, StructuredSecurities,
                      Tranche, generate_loan_tape, generate_scenarios, simulate_pool, pool_horizon)


@pytest.fixture(scope="session")
def pool():
    return generate_loan_tape(60, seed=3)


@pytest.fixture
def no_risk_cfg():
    """Zero defaults, zero prepayments: pure amortisation."""
    zero = {k: 0.0 for k in ScenarioConfig().base_cdr}
    return ScenarioConfig(base_cdr=zero, base_cpr=dict(zero), rate_floor=0.0)


@pytest.fixture
def simple_pool():
    return LoanPool([
        AutoLoan(1, 20_000, 0.06, 60, 10, 25_000, 700),
        FixedMortgage(2, 200_000, 0.05, 240, 12, 300_000, 740),
    ])


def make_cf(pool, cfg, n=20, seed=0):
    rng = np.random.default_rng(seed)
    scen = generate_scenarios(cfg, n, pool_horizon(pool, cfg), rng)
    return simulate_pool(pool, scen, cfg, rng)
