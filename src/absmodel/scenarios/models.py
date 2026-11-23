"""Scenario assumptions and generation.

A scenario (one Monte Carlo path) consists of
  * a short-rate path (Vasicek, exact monthly discretisation, floored at 0),
  * a macro stress factor ``z ~ N(0,1)`` shared by all loans, which scales
    defaults and depresses house-price drift,
  * a value index for each collateral class.

ALL DEFAULT PARAMETERS ARE ILLUSTRATIVE PLACEHOLDERS, not fitted to data. Use
``calibrate_vasicek`` and your own default/prepayment history to replace them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..assets import ASSET_PARAMS, AssetKind
from ..loans import LoanKind


@dataclass(frozen=True)
class ScenarioConfig:
    # --- short rate (Vasicek) ---
    r0: float = 0.04
    kappa: float = 0.15          # mean-reversion speed (per year)
    theta: float = 0.035         # long-run mean
    sigma: float = 0.012         # annual vol of the short rate
    rate_floor: float = 0.0

    # --- behaviour, indexed by LoanKind ---
    base_cdr: dict = field(default_factory=lambda: {LoanKind.AUTO: 0.03, LoanKind.MORTGAGE: 0.008})
    base_cpr: dict = field(default_factory=lambda: {LoanKind.AUTO: 0.12, LoanKind.MORTGAGE: 0.06})
    refi_sensitivity: dict = field(default_factory=lambda: {LoanKind.AUTO: 3.0, LoanKind.MORTGAGE: 25.0})
    market_spread: dict = field(default_factory=lambda: {LoanKind.AUTO: 0.03, LoanKind.MORTGAGE: 0.025})

    default_ramp_months: int = 24    # defaults season in over this many months
    prepay_ramp_months: int = 30     # prepayments season in (PSA-like)
    fico_slope: float = 1.0          # default multiplier exp(-slope*(fico-700)/100)
    ltv_default_sens: float = 3.0    # default multiplier exp(sens*(LTV-0.8)), clipped
    payment_shock_sens: float = 2.0  # variable loans: default mult exp(sens*(rate-rate0))

    # --- macro ---
    macro_sigma: float = 0.5         # lognormal vol of the systematic default multiplier
    default_scale: float = 1.0       # stress knob: scales default FREQUENCY only
    value_shock: float = 0.0         # stress knob: one-off fractional drop in all collateral
                                     # values after month 0 (raises loss SEVERITY)
    asset_correlation: float = 0.8   # correlation of value shocks across asset classes
    asset_params: dict = field(default_factory=lambda: dict(ASSET_PARAMS))  # AssetKind -> AssetParams


@dataclass(frozen=True)
class Scenarios:
    short_rate: np.ndarray      # (S, T+1) rate at month t
    default_mult: np.ndarray    # (S,)
    asset_index: np.ndarray     # (S, T+1, 3) value index, 1.0 at t=0


def simulate_vasicek(r0: float, kappa: float, theta: float, sigma: float,
                     n_sims: int, n_steps: int, rng: np.random.Generator,
                     floor: float = 0.0, dt: float = 1.0 / 12.0) -> np.ndarray:
    """Exact-discretisation Vasicek paths, shape (n_sims, n_steps + 1)."""
    decay = np.exp(-kappa * dt)
    sd = sigma * np.sqrt((1.0 - np.exp(-2.0 * kappa * dt)) / (2.0 * kappa)) if kappa > 0 else sigma * np.sqrt(dt)
    r = np.empty((n_sims, n_steps + 1))
    r[:, 0] = r0
    eps = rng.standard_normal((n_sims, n_steps))
    for t in range(n_steps):
        r[:, t + 1] = np.maximum(theta + (r[:, t] - theta) * decay + sd * eps[:, t], floor)
    return r


def calibrate_vasicek(series, dt: float = 1.0 / 12.0) -> dict:
    """Fit Vasicek (kappa, theta, sigma) to an observed short-rate series by AR(1) OLS.

    ``series`` is a 1-D array of rates observed at spacing ``dt`` years (e.g. monthly
    FRED observations as decimals). Requires a mean-reverting sample (slope in (0,1)).
    """
    x = np.asarray(series, dtype=float)
    if x.ndim != 1 or len(x) < 24:
        raise ValueError("need a 1-D series of at least 24 observations")
    X, Y = x[:-1], x[1:]
    b, a = np.polyfit(X, Y, 1)
    if not 0.0 < b < 1.0:
        raise ValueError(f"series is not mean-reverting (AR(1) slope={b:.4f})")
    resid = Y - (a + b * X)
    kappa = -np.log(b) / dt
    theta = a / (1.0 - b)
    sigma = resid.std(ddof=2) * np.sqrt(2.0 * kappa / (1.0 - b * b))
    return {"kappa": float(kappa), "theta": float(theta), "sigma": float(sigma)}


def generate_scenarios(cfg: ScenarioConfig, n_sims: int, horizon: int,
                       rng: np.random.Generator) -> Scenarios:
    short = simulate_vasicek(cfg.r0, cfg.kappa, cfg.theta, cfg.sigma,
                             n_sims, horizon, rng, cfg.rate_floor)
    z = rng.standard_normal(n_sims)
    default_mult = np.exp(cfg.macro_sigma * z - 0.5 * cfg.macro_sigma ** 2)

    # Correlated monthly value shocks across the three asset classes.
    common = rng.standard_normal((n_sims, horizon))
    idx = np.ones((n_sims, horizon + 1, len(AssetKind)))
    for kind in AssetKind:
        p = cfg.asset_params[kind]
        own = rng.standard_normal((n_sims, horizon))
        rho = cfg.asset_correlation
        eps = rho * common + np.sqrt(1.0 - rho ** 2) * own
        drift = np.log1p(p.annual_drift) - p.macro_beta * z          # (S,) stress lowers drift
        mu = (drift - 0.5 * p.annual_vol ** 2)[:, None] / 12.0
        log_inc = mu + p.annual_vol / np.sqrt(12.0) * eps
        idx[:, 1:, kind] = np.exp(np.cumsum(log_inc, axis=1))
    idx[:, 1:, :] *= 1.0 - cfg.value_shock
    return Scenarios(short_rate=short, default_mult=default_mult, asset_index=idx)
