"""Loan definitions."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from ..assets import Asset, AssetKind


class LoanKind(IntEnum):
    AUTO = 0
    MORTGAGE = 1


def level_payment(balance: float, annual_rate: float, months: int) -> float:
    """Level monthly payment that fully amortises ``balance`` over ``months``."""
    if months <= 0:
        raise ValueError("months must be positive")
    r = annual_rate / 12.0
    if r == 0:
        return balance / months
    return balance * r / (1.0 - (1.0 + r) ** (-months))


@dataclass(frozen=True)
class Loan:
    """A single loan as of the cut-off date.

    ``rate`` is the annual coupon at the cut-off date. For variable-rate loans
    the coupon resets monthly to ``short_rate + spread`` in the simulation.
    """
    loan_id: int
    kind: LoanKind
    balance: float          # current outstanding principal
    rate: float             # current annual coupon
    term: int               # original term in months
    age: int                # months elapsed since origination
    asset: Asset
    credit_score: int = 700
    variable: bool = False
    spread: float = 0.0     # margin over the short rate (variable loans)

    def __post_init__(self) -> None:
        if self.balance <= 0:
            raise ValueError("balance must be positive")
        if not 0 <= self.age < self.term:
            raise ValueError("need 0 <= age < term")
        if self.rate < 0:
            raise ValueError("rate must be non-negative")

    @property
    def remaining_term(self) -> int:
        return self.term - self.age

    @property
    def ltv(self) -> float:
        return self.balance / self.asset.value

    @property
    def payment(self) -> float:
        return level_payment(self.balance, self.rate, self.remaining_term)


def AutoLoan(loan_id: int, balance: float, rate: float, term: int, age: int,  # noqa: N802
             car_value: float, credit_score: int = 700) -> Loan:
    return Loan(loan_id, LoanKind.AUTO, balance, rate, term, age,
                Asset(car_value, AssetKind.CAR), credit_score)


def FixedMortgage(loan_id: int, balance: float, rate: float, term: int, age: int,  # noqa: N802
                  home_value: float, credit_score: int = 720,
                  vacation: bool = False) -> Loan:
    kind = AssetKind.VACATION_HOME if vacation else AssetKind.PRIMARY_HOME
    return Loan(loan_id, LoanKind.MORTGAGE, balance, rate, term, age,
                Asset(home_value, kind), credit_score)


def VariableMortgage(loan_id: int, balance: float, rate: float, spread: float,  # noqa: N802
                     term: int, age: int, home_value: float,
                     credit_score: int = 720, vacation: bool = False) -> Loan:
    kind = AssetKind.VACATION_HOME if vacation else AssetKind.PRIMARY_HOME
    return Loan(loan_id, LoanKind.MORTGAGE, balance, rate, term, age,
                Asset(home_value, kind), credit_score, True, spread)
