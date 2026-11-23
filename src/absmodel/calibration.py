"""Calibrate ScenarioConfig to public time series (e.g. FRED) and observed loss rates.

What this module can and cannot identify
  * Rate model, collateral-value drift/vol and market spreads are estimated directly
    from time series.
  * Default LEVELS are solved so that the model's life-average annualised net loss rate
    matches an observed charge-off rate. Net charge-offs are frequency x severity, so a
    charge-off series alone cannot separate the two: the solved CDR is conditional on the
    model's own severity (recovery rates, LTV). Separating them needs loan-level data.
  * Prepayment speeds, credit-score / LTV effects and auto depreciation are NOT estimated
    here (they need loan-level data); they keep their documented placeholder values.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .assets import ASSET_PARAMS, AssetKind, AssetParams
from .loans import LoanKind
from .scenarios import ScenarioConfig, calibrate_vasicek, generate_scenarios

# ---------------------------------------------------------------- loading
def read_fred(path: str | Path) -> pd.Series:
    """Read a FRED ``fredgraph.csv`` into a float Series indexed by date."""
    df = pd.read_csv(path, na_values=[".", ""])
    s = pd.Series(df.iloc[:, 1].astype(float).values,
                  index=pd.to_datetime(df.iloc[:, 0]), name=df.columns[1])
    return s.dropna().sort_index()


def monthly(s: pd.Series) -> pd.Series:
    """Resample to month-start means (weekly -> monthly; monthly unchanged)."""
    return s.resample("MS").mean().dropna()


# ---------------------------------------------------------------- fitters
def fit_short_rate(rate_pct: pd.Series, start: str) -> dict:
    """Vasicek fit to a short-rate series quoted in percent (monthly spacing)."""
    x = monthly(rate_pct).loc[start:] / 100.0
    fit = calibrate_vasicek(x.values)
    fit.update(r0=float(x.iloc[-1]), n_obs=int(len(x)), start=str(x.index[0].date()),
               end=str(x.index[-1].date()))
    return fit


def fit_value_index(index: pd.Series, start: str) -> dict:
    """Annual drift and volatility of a price index from overlapping year-on-year log changes.

    ``annual_drift`` is the arithmetic expected annual growth, matching how the simulator
    parameterises ``AssetParams.annual_drift`` (E[index_t] = (1 + drift)^t).
    """
    x = monthly(index).loc[start:]
    yoy = np.log(x).diff(12).dropna()
    vol = float(yoy.std(ddof=1))
    mean_log = float(yoy.mean())
    return {"annual_drift": float(np.exp(mean_log + 0.5 * vol ** 2) - 1.0), "annual_vol": vol,
            "n_obs": int(len(yoy)), "start": str(x.index[0].date()), "end": str(x.index[-1].date())}


def mean_spread(rate_pct: pd.Series, base_pct: pd.Series, start: str) -> dict:
    """Mean of (rate - base) in decimals over dates where both are observed."""
    d = (monthly(rate_pct) - monthly(base_pct)).dropna().loc[start:] / 100.0
    return {"spread": float(d.mean()), "sd": float(d.std(ddof=1)), "n_obs": int(len(d)),
            "start": str(d.index[0].date()), "end": str(d.index[-1].date())}


def mean_rate(rate_pct: pd.Series, start: str) -> dict:
    x = monthly(rate_pct).loc[start:] / 100.0
    return {"mean": float(x.mean()), "n_obs": int(len(x)),
            "start": str(x.index[0].date()), "end": str(x.index[-1].date())}


# ---------------------------------------------------------------- default levels
def pool_loss_stats(cfg: ScenarioConfig, kind: LoanKind, n_loans: int = 200,
                    n_sims: int = 200, seed: int = 0) -> dict:
    """Life-average annualised loss statistics implied by ``cfg`` for a pool of one loan kind.

    net_loss_rate = sum(net loss) / sum(performing balance-months) * 12; likewise
    default_rate for defaulted balance; severity = net loss / defaulted balance.
    The same seed is used for every call so results are deterministic in ``cfg``.
    """
    from .cashflows import pool_horizon, simulate_pool
    from .data import generate_loan_tape

    pool = generate_loan_tape(n_loans, seed, mortgage_share=1.0 if kind is LoanKind.MORTGAGE else 0.0,
                              short_rate=cfg.r0)
    rng = np.random.default_rng(seed + 1)
    scen = generate_scenarios(cfg, n_sims, pool_horizon(pool, cfg), rng)
    cf = simulate_pool(pool, scen, cfg, rng)
    exposure = cf.beginning_balance.sum()
    return {"net_loss_rate": float(cf.net_loss.sum() / exposure * 12.0),
            "default_rate": float(cf.default_balance.sum() / exposure * 12.0),
            "severity": float(cf.net_loss.sum() / max(cf.default_balance.sum(), 1e-12))}


def model_net_loss_rate(cfg: ScenarioConfig, kind: LoanKind, **kw) -> float:
    return pool_loss_stats(cfg, kind, **kw)["net_loss_rate"]


def calibrate_base_cdr(kind: LoanKind, target_net_loss_rate: float, cfg: ScenarioConfig,
                       lo: float = 1e-5, hi: float = 0.6, iters: int = 28, **kw) -> dict:
    """Solve ``base_cdr[kind]`` so the model's net loss rate equals the target (bisection in log CDR).

    Returns the solved CDR plus diagnostics. Raises if the target is outside what the model
    can produce on the bracket, rather than returning a clipped value silently.
    """
    def f(cdr: float) -> float:
        c = replace(cfg, base_cdr={**cfg.base_cdr, kind: cdr})
        return model_net_loss_rate(c, kind, **kw)

    flo, fhi = f(lo), f(hi)
    if not flo <= target_net_loss_rate <= fhi:
        raise ValueError(f"target {target_net_loss_rate:.5f} outside model range [{flo:.5f}, {fhi:.5f}]")
    a, b = np.log(lo), np.log(hi)
    for _ in range(iters):
        m = 0.5 * (a + b)
        if f(float(np.exp(m))) < target_net_loss_rate:
            a = m
        else:
            b = m
    cdr = float(np.exp(0.5 * (a + b)))
    final = pool_loss_stats(replace(cfg, base_cdr={**cfg.base_cdr, kind: cdr}), kind, **kw)
    return {"base_cdr": cdr, "target_net_loss_rate": target_net_loss_rate,
            "achieved_net_loss_rate": final["net_loss_rate"],
            "implied_annual_default_rate": final["default_rate"],
            "implied_loss_severity": final["severity"]}


# ---------------------------------------------------------------- persistence
def config_from_calibration(cal: dict, base: ScenarioConfig | None = None) -> ScenarioConfig:
    """Build a ScenarioConfig from a calibration dict (as written by ``scripts/calibrate.py``)."""
    cfg = base or ScenarioConfig()
    v = cal["short_rate"]
    kw = dict(r0=v["r0"], kappa=v["kappa"], theta=v["theta"], sigma=v["sigma"])
    ms = dict(cfg.market_spread)
    for name, key in (("MORTGAGE", LoanKind.MORTGAGE), ("AUTO", LoanKind.AUTO)):
        if name in cal.get("market_spread", {}):
            ms[key] = cal["market_spread"][name]["spread"]
    kw["market_spread"] = ms
    cdr = dict(cfg.base_cdr)
    for name, d in cal.get("default_calibration", {}).items():
        cdr[LoanKind[name]] = d["base_cdr"]
    kw["base_cdr"] = cdr
    ap = dict(cfg.asset_params)
    hp = cal.get("home_price")
    if hp:
        prim = ap[AssetKind.PRIMARY_HOME]
        ap[AssetKind.PRIMARY_HOME] = replace(prim, annual_drift=hp["annual_drift"], annual_vol=hp["annual_vol"])
        vac = ap[AssetKind.VACATION_HOME]
        # No vacation-home series: keep the placeholder drift gap and vol ratio relative to primary.
        old_p = ASSET_PARAMS[AssetKind.PRIMARY_HOME]
        ap[AssetKind.VACATION_HOME] = replace(
            vac, annual_drift=hp["annual_drift"] + (vac.annual_drift - old_p.annual_drift),
            annual_vol=hp["annual_vol"] * (vac.annual_vol / old_p.annual_vol))
    kw["asset_params"] = ap
    return replace(cfg, **kw)


def load_config(path: str | Path) -> ScenarioConfig:
    return config_from_calibration(json.loads(Path(path).read_text()))
