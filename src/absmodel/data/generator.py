"""Synthetic loan tape generator and a default capital structure.

The distributions below are illustrative, chosen to look like a mixed auto/mortgage
pool; they are NOT fitted to any dataset. Swap in a real tape via ``LoanPool.from_csv``.
"""
from __future__ import annotations

import numpy as np

from ..assets import Asset, AssetKind
from ..liabilities import PaydownMode, StructuredSecurities, Tranche
from ..loans import Loan, LoanKind, LoanPool


def generate_loan_tape(n: int = 500, seed: int = 0, mortgage_share: float = 0.6,
                       variable_share: float = 0.15, short_rate: float = 0.04) -> LoanPool:
    if n <= 0:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    loans: list[Loan] = []
    for i in range(n):
        if rng.random() < mortgage_share:
            bal = float(np.clip(rng.lognormal(np.log(250_000), 0.45), 50_000, 1_500_000))
            term = int(rng.choice([360, 180], p=[0.8, 0.2]))
            age = int(rng.integers(0, min(72, term - 1)))
            ltv = float(rng.uniform(0.40, 0.90))
            vacation = bool(rng.random() < 0.10)
            fico = int(np.clip(rng.normal(735, 45), 580, 820))
            variable = bool(rng.random() < variable_share)
            if variable:
                spread = float(np.clip(rng.normal(0.02, 0.003), 0.01, 0.035))
                rate = short_rate + spread
            else:
                spread = 0.0
                rate = float(np.clip(rng.normal(0.055, 0.0075), 0.03, 0.09))
            kind_a = AssetKind.VACATION_HOME if vacation else AssetKind.PRIMARY_HOME
            loans.append(Loan(i, LoanKind.MORTGAGE, round(bal, 2), round(rate, 5), term, age,
                              Asset(round(bal / ltv, 2), kind_a), fico, variable, round(spread, 5)))
        else:
            bal = float(np.clip(rng.lognormal(np.log(22_000), 0.4), 5_000, 70_000))
            term = int(rng.choice([48, 60, 72], p=[0.15, 0.5, 0.35]))
            age = int(rng.integers(0, term // 2))
            ltv = float(rng.uniform(0.60, 1.20))
            fico = int(np.clip(rng.normal(690, 60), 500, 820))
            rate = float(np.clip(rng.normal(0.07, 0.02), 0.03, 0.18))
            loans.append(Loan(i, LoanKind.AUTO, round(bal, 2), round(rate, 5), term, age,
                              Asset(round(bal / ltv, 2), AssetKind.CAR), fico))
    return LoanPool(loans)


def default_deal(pool_balance: float, *, mode: PaydownMode = PaydownMode.SEQUENTIAL,
                 turbo: bool = False) -> StructuredSecurities:
    """A senior/mezzanine/junior structure with ~10% overcollateralisation and a reserve."""
    return StructuredSecurities(
        tranches=(
            Tranche("A", round(0.70 * pool_balance, 2), 0.045),
            Tranche("B", round(0.12 * pool_balance, 2), 0.060),
            Tranche("C", round(0.08 * pool_balance, 2), 0.085),
        ),
        mode=mode,
        reserve_initial=round(0.005 * pool_balance, 2),
        reserve_target=round(0.010 * pool_balance, 2),
        turbo=turbo,
    )
