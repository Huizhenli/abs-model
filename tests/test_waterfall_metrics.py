import numpy as np
import pytest

from absmodel import (PaydownMode, ScenarioConfig, StructuredSecurities, Tranche, TrancheKind,
                      irr_monthly, rating_from_dirr, run_waterfall, tranche_metrics)
from absmodel.metrics import effective_annual
from conftest import make_cf


def deal_for(pool, **kw):
    b = pool.balance
    return StructuredSecurities(
        (Tranche("A", 0.6 * b, 0.04), Tranche("B", 0.2 * b, 0.07)),
        reserve_initial=0.005 * b, reserve_target=0.01 * b, **kw)


@pytest.mark.parametrize("mode", list(PaydownMode))
@pytest.mark.parametrize("turbo", [False, True])
def test_cash_conservation(pool, mode, turbo):
    """pool cash + initial reserve == tranche payments + residual + final reserve."""
    cf = make_cf(pool, ScenarioConfig(default_scale=3.0), n=30)
    deal = deal_for(pool, mode=mode, turbo=turbo)
    wf = run_waterfall(deal, cf)
    paid = sum(wf.cash(n).sum(1) for n in wf.names)
    lhs = cf.interest.sum(1) + cf.principal_collections.sum(1) + deal.reserve_initial
    rhs = paid + wf.residual.sum(1) + wf.reserve_balance[:, -1]
    np.testing.assert_allclose(lhs, rhs, rtol=1e-9, atol=1e-4)


def test_balances_never_negative_and_never_overpaid(pool):
    cf = make_cf(pool, ScenarioConfig(), n=30)
    deal = deal_for(pool)
    wf = run_waterfall(deal, cf)
    for t in deal.tranches:
        assert (wf.end_balance[t.name] >= -1e-6).all()
        assert (wf.principal_paid[t.name].sum(1) <= t.notional + 1e-4).all()


def test_sequential_pays_senior_first(pool, no_risk_cfg):
    cf = make_cf(pool, no_risk_cfg, n=5)
    wf = run_waterfall(deal_for(pool), cf)
    first_b = (wf.principal_paid["B"] > 0).argmax(1)
    a_done = (wf.end_balance["A"] <= 0.01).argmax(1)
    assert (first_b >= a_done).all()


def test_pro_rata_pays_both_together(pool, no_risk_cfg):
    cf = make_cf(pool, no_risk_cfg, n=5)
    wf = run_waterfall(deal_for(pool, mode=PaydownMode.PRO_RATA), cf)
    # month 0 cash goes to topping up the reserve; from month 1 principal is shared pro rata
    pa, pb = wf.principal_paid["A"][:, 1], wf.principal_paid["B"][:, 1]
    assert (pa > 0).all() and (pb > 0).all()
    np.testing.assert_allclose(pa / pb, 3.0, rtol=1e-6)   # 60% : 20% notionals


def test_no_loss_scenario_gives_coupon_irr_and_aaa(pool, no_risk_cfg):
    cf = make_cf(pool, no_risk_cfg, n=5)
    deal = deal_for(pool)
    wf = run_waterfall(deal, cf)
    m = tranche_metrics(deal["A"], wf)
    promised = (1 + 0.04 / 12) ** 12 - 1
    np.testing.assert_allclose(m.irr, promised, atol=1e-6)
    assert (m.dirr_bps < 0.01).all()
    assert (m.principal_loss == 0).all()
    assert rating_from_dirr(float(np.nanmean(m.dirr_bps))) == "Aaa"


def test_junior_loses_before_senior_under_stress():
    from absmodel import generate_loan_tape
    pool = generate_loan_tape(60, seed=3, mortgage_share=0.0)   # autos: low recoveries
    b = pool.balance
    deal = StructuredSecurities((Tranche("A", 0.5 * b, 0.04), Tranche("B", 0.45 * b, 0.07)))
    wf = run_waterfall(deal, make_cf(pool, ScenarioConfig(default_scale=25.0), n=60))
    a, bm = tranche_metrics(deal["A"], wf), tranche_metrics(deal["B"], wf)
    assert bm.principal_loss.mean() > 0.1          # the stress is actually biting
    assert a.principal_loss.mean() < bm.principal_loss.mean()
    assert np.nanmean(a.dirr_bps) < np.nanmean(bm.dirr_bps)


def test_turbo_shortens_senior_life(pool):
    cf = make_cf(pool, ScenarioConfig(), n=30)
    base = tranche_metrics(deal_for(pool)["A"], run_waterfall(deal_for(pool), cf))
    turbo = tranche_metrics(deal_for(pool, turbo=True)["A"], run_waterfall(deal_for(pool, turbo=True), cf))
    assert np.nanmean(turbo.avg_life) < np.nanmean(base.avg_life)


def test_io_and_po_tranches(pool, no_risk_cfg):
    b = pool.balance
    deal = StructuredSecurities((
        Tranche("S", 0.7 * b, 0.05),
        Tranche("PO", 0.1 * b, 0.0, TrancheKind.PO, price=0.7),
        Tranche("IO", 0.1 * b, 0.02, TrancheKind.IO, price=0.08, reference="S"),
    ))
    wf = run_waterfall(deal, make_cf(pool, no_risk_cfg, n=4))
    io, po = tranche_metrics(deal["IO"], wf), tranche_metrics(deal["PO"], wf)
    assert wf.principal_paid["IO"].sum() == 0 and wf.interest_paid["PO"].sum() == 0
    assert (po.irr > 0).all()                      # bought at a discount, repaid at par
    assert np.isnan(io.dirr_bps).all() and np.isnan(po.dirr_bps).all()
    # IO interest = strip rate on the senior's balance
    assert wf.interest_paid["IO"].sum() > 0


def test_irr_known_values():
    # 100 invested, 5 per month for 24 months then 100 back at month 24 at par => 5%/12 monthly
    cash = np.full((1, 24), 100 * 0.05 / 12)
    cash[0, -1] += 100
    np.testing.assert_allclose(irr_monthly(cash, 100.0), 0.05 / 12, atol=1e-8)
    assert irr_monthly(np.zeros((2, 6)), 100.0).tolist() == [-1.0, -1.0]
    assert effective_annual(np.array([0.0]))[0] == 0.0


def test_rating_map_edges():
    assert rating_from_dirr(0.0) == "Aaa"
    assert rating_from_dirr(183.0) == "B1"
    assert rating_from_dirr(10_000.0) == "Caa3"
    assert rating_from_dirr(20_000.0) == "Ca"
    assert rating_from_dirr(float("nan")) == "n/a"


def test_tranche_and_deal_validation(pool):
    with pytest.raises(ValueError):
        Tranche("x", -1, 0.05)
    with pytest.raises(ValueError):
        Tranche("x", 1, 0.05, TrancheKind.PO)
    with pytest.raises(ValueError):
        Tranche("x", 1, 0.0, TrancheKind.IO)
    with pytest.raises(ValueError):
        StructuredSecurities((Tranche("A", 1, 0.1), Tranche("A", 1, 0.1)))
    with pytest.raises(ValueError):
        StructuredSecurities((Tranche("IO", 1, 0.1, TrancheKind.IO),))
