"""Tranche performance metrics: IRR, Average Life, DIRR, rating.

Conventions
  * Cash flows arrive at the end of each month (month 1 is the first payment).
  * Yields are *effective annual*: ``(1 + monthly IRR)**12 - 1``. A coupon ``c`` (quoted
    nominal, paid monthly) has promised yield ``(1 + c/12)**12 - 1``, so DIRR compares
    like with like.
  * DIRR (reduction in yield) = promised yield - realised yield, floored at 0 and
    reported in basis points. It is defined here only for STANDARD tranches bought at
    par; for IO/PO/discount tranches it is NaN (the promised yield is not the coupon).
  * Average Life = sum(t * principal_t) / (12 * sum(principal_t)) in years, over the
    principal actually received.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .liabilities import Tranche, TrancheKind
from .waterfall import WaterfallResult

# Idealised DIRR-to-rating mapping (basis points, upper bound of each category),
# in the style of Moody's idealised table.
# NOTE: these values were entered from memory of the commonly cited table and have NOT
# been verified against Moody's current "Rating Symbols and Definitions". Replace
# DIRR_TABLE with the official numbers before relying on the ratings.
DIRR_TABLE: tuple[tuple[str, float], ...] = (
    ("Aaa", 0.06), ("Aa1", 0.67), ("Aa2", 1.3), ("Aa3", 2.7),
    ("A1", 5.2), ("A2", 8.9), ("A3", 13.0),
    ("Baa1", 19.0), ("Baa2", 27.0), ("Baa3", 46.0),
    ("Ba1", 72.0), ("Ba2", 106.0), ("Ba3", 143.0),
    ("B1", 183.0), ("B2", 231.0), ("B3", 311.0),
    ("Caa1", 2500.0), ("Caa2", 5000.0), ("Caa3", 10000.0),
)


def rating_from_dirr(dirr_bps: float, table=DIRR_TABLE) -> str:
    """First rating whose DIRR bound is >= the observed expected DIRR; 'Ca' beyond the table."""
    if np.isnan(dirr_bps):
        return "n/a"
    for name, bound in table:
        if dirr_bps <= bound:
            return name
    return "Ca"


def irr_monthly(cash: np.ndarray, investment: float, iters: int = 80) -> np.ndarray:
    """Monthly IRR for each row of ``cash`` (S, T) by vectorised bisection.

    NPV is strictly decreasing in the rate for non-negative flows, so bisection on
    [-0.5, 1.0] is safe. Rows with no cash return -1.0 (total loss); rows that cannot
    reach the lower bound are clipped to it.
    """
    cash = np.asarray(cash, dtype=float)
    S, T = cash.shape
    t = np.arange(1, T + 1)[None, :]
    lo = np.full((S, 1), -0.5)
    hi = np.full((S, 1), 1.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        npv = (cash * (1.0 + mid) ** (-t)).sum(1, keepdims=True) - investment
        pos = npv > 0          # rate too low -> raise it
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    out = 0.5 * (lo + hi)[:, 0]
    out[cash.sum(1) <= 0] = -1.0
    return out


def effective_annual(monthly: np.ndarray) -> np.ndarray:
    return (1.0 + np.asarray(monthly, dtype=float)) ** 12 - 1.0


@dataclass(frozen=True)
class TrancheMetrics:
    """Per-scenario metrics for one tranche; every array has shape (S,)."""
    name: str
    irr: np.ndarray            # effective annual
    dirr_bps: np.ndarray       # NaN where undefined
    avg_life: np.ndarray       # years; NaN if no principal received / not applicable
    payoff_month: np.ndarray   # NaN if not retired within the horizon / not applicable
    principal_loss: np.ndarray # fraction of principal never repaid (0 for IO)


def tranche_metrics(tr: Tranche, wf: WaterfallResult, payoff_tol: float = 0.01) -> TrancheMetrics:
    cash = wf.cash(tr.name)
    S, T = cash.shape
    irr = effective_annual(irr_monthly(cash, tr.investment))

    if tr.kind is TrancheKind.STANDARD and tr.price == 1.0:
        promised = (1.0 + tr.rate / 12.0) ** 12 - 1.0
        dirr = np.clip(promised - irr, 0.0, None) * 1e4
    else:
        dirr = np.full(S, np.nan)

    if tr.bears_principal:
        pp = wf.principal_paid[tr.name]
        months = np.arange(1, T + 1)[None, :]
        tot = pp.sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            al = np.where(tot > 0, (pp * months).sum(1) / (12.0 * tot), np.nan)
        retired = wf.end_balance[tr.name] <= payoff_tol
        payoff = np.where(retired.any(1), retired.argmax(1) + 1.0, np.nan)
        loss = np.clip(1.0 - tot / tr.notional, 0.0, 1.0)
        loss = np.where(loss < 1e-9, 0.0, loss)   # strip float noise
    else:
        al = np.full(S, np.nan)
        payoff = np.full(S, np.nan)
        loss = np.zeros(S)
    return TrancheMetrics(tr.name, irr, dirr, al, payoff, loss)
