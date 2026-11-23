"""Collateral assets and their (illustrative) value dynamics.

Each asset class has an annual drift, an annual volatility and liquidation
parameters. Cars depreciate deterministically; homes follow a lognormal index
whose drift is reduced in bad macro scenarios (see ``scenarios``).

NOTE: parameter values are illustrative placeholders, not fitted to data (``carrying_cost``
in particular is an assumption: charge-off data cannot separate it from default frequency).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class AssetKind(IntEnum):
    CAR = 0
    PRIMARY_HOME = 1
    VACATION_HOME = 2


@dataclass(frozen=True)
class AssetParams:
    annual_drift: float      # expected annual value change (negative = depreciation)
    annual_vol: float        # annual volatility of the value index
    recovery_rate: float     # share of market value recovered on liquidation (after costs)
    recovery_lag: int        # months between default and receipt of recovery
    macro_beta: float        # drift reduction per unit of macro stress (annualised)
    carrying_cost: float = 0.0  # liquidation costs as a share of defaulted balance (accrued interest,
                                # servicer advances, legal); deducted from proceeds


ASSET_PARAMS: dict[AssetKind, AssetParams] = {
    AssetKind.CAR: AssetParams(-0.15, 0.00, 0.60, 3, 0.00),
    AssetKind.PRIMARY_HOME: AssetParams(0.03, 0.06, 0.80, 12, 0.04, 0.10),
    AssetKind.VACATION_HOME: AssetParams(0.02, 0.10, 0.70, 12, 0.06, 0.10),
}


@dataclass(frozen=True)
class Asset:
    """A collateral asset with a current market value."""
    value: float
    kind: AssetKind = AssetKind.CAR

    def __post_init__(self) -> None:
        if self.value <= 0:
            raise ValueError("asset value must be positive")

    @property
    def params(self) -> AssetParams:
        return ASSET_PARAMS[self.kind]

    def expected_value(self, months: float) -> float:
        """Deterministic expected value after ``months`` (no volatility)."""
        return self.value * (1.0 + self.params.annual_drift) ** (months / 12.0)


def Car(value: float) -> Asset:  # noqa: N802 - factory mirrors a class name
    return Asset(value, AssetKind.CAR)


def PrimaryHome(value: float) -> Asset:  # noqa: N802
    return Asset(value, AssetKind.PRIMARY_HOME)


def VacationHome(value: float) -> Asset:  # noqa: N802
    return Asset(value, AssetKind.VACATION_HOME)
