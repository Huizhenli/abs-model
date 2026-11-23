import numpy as np
import pytest

from conftest import make_cf


def test_pure_amortisation_pays_back_exactly(simple_pool, no_risk_cfg):
    cf = make_cf(simple_pool, no_risk_cfg)
    assert cf.default_balance.sum() == 0 and cf.prepayment.sum() == 0
    np.testing.assert_allclose(cf.sched_principal.sum(1), simple_pool.balance, rtol=1e-9)


def test_pool_principal_conservation_with_risk(pool):
    """Every dollar of initial balance leaves the pool as sched principal, prepayment or default."""
    from absmodel import ScenarioConfig
    cf = make_cf(pool, ScenarioConfig(), n=40)
    removed = cf.sched_principal.sum(1) + cf.prepayment.sum(1) + cf.default_balance.sum(1)
    np.testing.assert_allclose(removed, pool.balance, rtol=1e-8)


def test_recovery_never_exceeds_defaults(pool):
    from absmodel import ScenarioConfig
    cf = make_cf(pool, ScenarioConfig(default_scale=5.0), n=40)
    assert (cf.recovery.sum(1) <= cf.default_balance.sum(1) + 1e-6).all()
    np.testing.assert_allclose(cf.default_balance.sum(1) - cf.recovery.sum(1),
                               cf.net_loss.sum(1), rtol=1e-8, atol=1e-6)


def test_more_stress_more_defaults(pool):
    from absmodel import ScenarioConfig
    lo = make_cf(pool, ScenarioConfig(default_scale=0.5), n=100).default_balance.sum()
    hi = make_cf(pool, ScenarioConfig(default_scale=4.0), n=100).default_balance.sum()
    assert hi > lo


def test_deterministic_given_seed(pool):
    from absmodel import ScenarioConfig
    a = make_cf(pool, ScenarioConfig(), n=10, seed=5)
    b = make_cf(pool, ScenarioConfig(), n=10, seed=5)
    np.testing.assert_array_equal(a.interest, b.interest)


def test_no_negative_flows(pool):
    from absmodel import ScenarioConfig
    cf = make_cf(pool, ScenarioConfig(default_scale=3.0), n=30)
    for arr in (cf.interest, cf.sched_principal, cf.prepayment, cf.recovery, cf.net_loss):
        assert (arr >= -1e-6).all()


def test_value_shock_raises_loss_severity_not_frequency(pool):
    from absmodel import ScenarioConfig
    base = make_cf(pool, ScenarioConfig(), n=100, seed=4)
    shocked = make_cf(pool, ScenarioConfig(value_shock=0.30), n=100, seed=4)
    assert shocked.net_loss.sum() > 1.5 * base.net_loss.sum()
    # loss per defaulted dollar goes up
    assert (shocked.net_loss.sum() / shocked.default_balance.sum()
            > base.net_loss.sum() / base.default_balance.sum())
