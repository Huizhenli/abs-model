"""A pool of loans, convertible to flat arrays for vectorised simulation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd

from ..assets import Asset, AssetKind
from .loan import Loan, LoanKind

CSV_COLUMNS = [
    "loan_id", "kind", "balance", "rate", "term", "age", "asset_value",
    "asset_kind", "credit_score", "variable", "spread",
]


@dataclass(frozen=True)
class PoolArrays:
    """Column-oriented view of a pool (one entry per loan)."""
    balance: np.ndarray
    rate: np.ndarray
    remaining: np.ndarray       # remaining term in months at cut-off
    age: np.ndarray
    kind: np.ndarray            # LoanKind values
    asset_kind: np.ndarray      # AssetKind values
    asset_value: np.ndarray
    credit_score: np.ndarray
    variable: np.ndarray        # bool
    spread: np.ndarray

    @property
    def n(self) -> int:
        return len(self.balance)


class LoanPool:
    def __init__(self, loans: Iterable[Loan]):
        self.loans: list[Loan] = list(loans)
        if not self.loans:
            raise ValueError("a pool needs at least one loan")

    def __len__(self) -> int:
        return len(self.loans)

    def __iter__(self) -> Iterator[Loan]:
        return iter(self.loans)

    @property
    def balance(self) -> float:
        return float(sum(l.balance for l in self.loans))

    @property
    def wac(self) -> float:
        """Balance-weighted average coupon."""
        return float(sum(l.balance * l.rate for l in self.loans) / self.balance)

    @property
    def wam(self) -> float:
        """Balance-weighted average remaining term (months)."""
        return float(sum(l.balance * l.remaining_term for l in self.loans) / self.balance)

    def to_arrays(self) -> PoolArrays:
        L = self.loans
        return PoolArrays(
            balance=np.array([l.balance for l in L], dtype=float),
            rate=np.array([l.rate for l in L], dtype=float),
            remaining=np.array([l.remaining_term for l in L], dtype=np.int64),
            age=np.array([l.age for l in L], dtype=np.int64),
            kind=np.array([int(l.kind) for l in L], dtype=np.int64),
            asset_kind=np.array([int(l.asset.kind) for l in L], dtype=np.int64),
            asset_value=np.array([l.asset.value for l in L], dtype=float),
            credit_score=np.array([l.credit_score for l in L], dtype=float),
            variable=np.array([l.variable for l in L], dtype=bool),
            spread=np.array([l.spread for l in L], dtype=float),
        )

    # ---- CSV round trip -------------------------------------------------
    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "loan_id": [l.loan_id for l in self.loans],
                "kind": [l.kind.name for l in self.loans],
                "balance": [l.balance for l in self.loans],
                "rate": [l.rate for l in self.loans],
                "term": [l.term for l in self.loans],
                "age": [l.age for l in self.loans],
                "asset_value": [l.asset.value for l in self.loans],
                "asset_kind": [l.asset.kind.name for l in self.loans],
                "credit_score": [l.credit_score for l in self.loans],
                "variable": [l.variable for l in self.loans],
                "spread": [l.spread for l in self.loans],
            }
        )[CSV_COLUMNS]

    def to_csv(self, path: str | Path) -> None:
        self.to_dataframe().to_csv(path, index=False)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "LoanPool":
        missing = set(CSV_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"loan tape is missing columns: {sorted(missing)}")
        loans = []
        for row in df.itertuples(index=False):
            loans.append(
                Loan(
                    loan_id=int(row.loan_id),
                    kind=LoanKind[str(row.kind)],
                    balance=float(row.balance),
                    rate=float(row.rate),
                    term=int(row.term),
                    age=int(row.age),
                    asset=Asset(float(row.asset_value), AssetKind[str(row.asset_kind)]),
                    credit_score=int(row.credit_score),
                    variable=bool(row.variable),
                    spread=float(row.spread),
                )
            )
        return cls(loans)

    @classmethod
    def from_csv(cls, path: str | Path) -> "LoanPool":
        return cls.from_dataframe(pd.read_csv(path))
