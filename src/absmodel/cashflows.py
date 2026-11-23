"""Vectorised pool cash-flow engine.

For a batch of ``S`` scenarios and ``N`` loans, each month every performing loan
either defaults, prepays in full, or makes its scheduled payment (competing risks).
Everything is an (S, N) array operation; the loop is only over months.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .assets import AssetKind
from .loans import LoanKind, LoanPool
from .scenarios import ScenarioConfig, Scenarios


@dataclass(frozen=True)
class PoolCashflows:
    """Aggregate pool flows per scenario and month, each of shape (S, T_total)."""
    interest: np.ndarray
    sched_principal: np.ndarray
    prepayment: np.ndarray
    recovery: np.ndarray          # liquidation proceeds, received after a lag
    default_balance: np.ndarray   # balance of loans defaulting in the month
    net_loss: np.ndarray          # default_balance - recovery (booked at default)
    beginning_balance: np.ndarray # performing balance at start of month

    @property
    def principal_collections(self) -> np.ndarray:
        return self.sched_principal + self.prepayment + self.recovery

    @property
    def n_months(self) -> int:
        return self.interest.shape[1]


def pool_horizon(pool: LoanPool, cfg: ScenarioConfig | None = None) -> int:
    """Months until the last loan matures, plus the longest recovery lag."""
    arr = pool.to_arrays()
    params = (cfg or ScenarioConfig()).asset_params
    max_lag = max(p.recovery_lag for p in params.values())
    return int(arr.remaining.max()) + max_lag


def simulate_pool(pool: LoanPool, scen: Scenarios, cfg: ScenarioConfig,
                  rng: np.random.Generator) -> PoolCashflows:
    a = pool.to_arrays()
    S = scen.short_rate.shape[0]
    N = a.n
    T_loans = int(a.remaining.max())
    ap = cfg.asset_params
    max_lag = max(p.recovery_lag for p in ap.values())
    T = T_loans + max_lag
    if scen.short_rate.shape[1] < T_loans + 1:
        raise ValueError("scenario horizon shorter than pool maturity")

    # Per-loan constants (N,)
    kind = a.kind
    cdr_base = np.array([cfg.base_cdr[LoanKind(k)] for k in kind])
    cpr_base = np.array([cfg.base_cpr[LoanKind(k)] for k in kind])
    refi_sens = np.array([cfg.refi_sensitivity[LoanKind(k)] for k in kind])
    mkt_spread = np.array([cfg.market_spread[LoanKind(k)] for k in kind])
    rec_rate = np.array([ap[AssetKind(k)].recovery_rate for k in a.asset_kind])
    carry = np.array([ap[AssetKind(k)].carrying_cost for k in a.asset_kind])
    rec_lag = np.array([ap[AssetKind(k)].recovery_lag for k in a.asset_kind])
    credit_mult = np.exp(-cfg.fico_slope * (a.credit_score - 700.0) / 100.0)
    lag_groups = [(int(l), np.flatnonzero(rec_lag == l)) for l in np.unique(rec_lag)]

    out = {k: np.zeros((S, T)) for k in
           ("interest", "sched", "prepay", "recov", "defbal", "loss", "beg")}
    rec_buf = np.zeros((S, T + max_lag + 1))

    bal = np.broadcast_to(a.balance, (S, N)).copy()
    macro = scen.default_mult[:, None]

    for t in range(T_loans):
        active = bal > 0.0
        if not active.any():
            break
        short = scen.short_rate[:, t][:, None]                         # (S,1)
        rate_m = np.where(a.variable, np.maximum(short + a.spread, 0.0), a.rate) / 12.0
        rem = np.maximum(a.remaining - t, 1)                           # (N,)

        # Scheduled payment on the current balance over the remaining term.
        with np.errstate(divide="ignore", invalid="ignore"):
            pmt = np.where(rate_m > 0,
                           bal * rate_m / (1.0 - (1.0 + rate_m) ** (-rem)),
                           bal / rem)
        interest_due = bal * rate_m
        sched = np.where(rem <= 1, bal, np.minimum(pmt - interest_due, bal))

        # Behaviour: default and prepayment hazards.
        value_idx = scen.asset_index[:, t, :][:, a.asset_kind]         # (S,N)
        asset_val = a.asset_value * value_idx
        ltv = bal / asset_val
        ltv_mult = np.clip(np.exp(cfg.ltv_default_sens * (ltv - 0.8)), 0.5, 5.0)
        shock = np.where(a.variable,
                         np.exp(np.clip(cfg.payment_shock_sens * (rate_m * 12.0 - a.rate), -0.5, 1.0)),
                         1.0)
        ramp_d = np.minimum((a.age + t + 1) / cfg.default_ramp_months, 1.0)
        cdr = (cdr_base * credit_mult * ramp_d * cfg.default_scale) * macro * ltv_mult * shock
        mdr = 1.0 - (1.0 - np.clip(cdr, 0.0, 0.99)) ** (1.0 / 12.0)

        ramp_p = np.minimum((a.age + t + 1) / cfg.prepay_ramp_months, 1.0)
        incentive = np.where(a.variable, 0.0, rate_m * 12.0 - (short + mkt_spread))
        cpr = np.clip(cpr_base * ramp_p * np.exp(refi_sens * incentive), 0.0, 0.95)
        smm = 1.0 - (1.0 - cpr) ** (1.0 / 12.0)

        u = rng.random((S, N))
        default = active & (u < mdr)
        prepay = active & ~default & (u < mdr + smm)
        perform = active & ~default

        sched_paid = np.where(perform, sched, 0.0)
        prepay_paid = np.where(prepay, bal - sched, 0.0)
        def_bal = np.where(default, bal, 0.0)
        recov = np.where(default, np.maximum(np.minimum(bal, asset_val * rec_rate) - carry * bal, 0.0), 0.0)

        out["interest"][:, t] = np.where(perform, interest_due, 0.0).sum(1)
        out["sched"][:, t] = sched_paid.sum(1)
        out["prepay"][:, t] = prepay_paid.sum(1)
        out["defbal"][:, t] = def_bal.sum(1)
        out["loss"][:, t] = (def_bal - recov).sum(1)
        out["beg"][:, t] = np.where(active, bal, 0.0).sum(1)
        for lag, cols in lag_groups:
            rec_buf[:, t + lag] += recov[:, cols].sum(1)

        bal = np.where(default, 0.0, bal - sched_paid - prepay_paid)
        bal[bal < 1e-6] = 0.0

    return PoolCashflows(
        interest=out["interest"], sched_principal=out["sched"], prepayment=out["prepay"],
        recovery=rec_buf[:, :T], default_balance=out["defbal"], net_loss=out["loss"],
        beginning_balance=out["beg"],
    )
