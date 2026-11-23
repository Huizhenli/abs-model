"""Tranche definitions."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TrancheKind(str, Enum):
    STANDARD = "standard"   # interest and principal
    IO = "io"               # interest only, on a reference balance
    PO = "po"               # principal only (no coupon)


@dataclass(frozen=True)
class Tranche:
    """A class of notes.

    ``notional`` is the face amount (for IO: the reference notional used to size the
    investment only; interest accrues on ``reference`` below). ``price`` is the
    fraction of face the investor pays; the initial investment is ``notional * price``.
    Position in ``StructuredSecurities.tranches`` sets seniority (first = most senior).
    """
    name: str
    notional: float
    rate: float = 0.0
    kind: TrancheKind = TrancheKind.STANDARD
    price: float = 1.0
    reference: str | None = None   # IO only: tranche whose balance accrues the strip; None = pool balance

    def __post_init__(self) -> None:
        if self.notional <= 0:
            raise ValueError(f"{self.name}: notional must be positive")
        if self.rate < 0:
            raise ValueError(f"{self.name}: rate must be non-negative")
        if not 0 < self.price <= 1.5:
            raise ValueError(f"{self.name}: price must be in (0, 1.5]")
        if self.kind is TrancheKind.PO and self.rate != 0:
            raise ValueError(f"{self.name}: a PO tranche has no coupon")
        if self.kind is TrancheKind.IO and self.rate <= 0:
            raise ValueError(f"{self.name}: an IO tranche needs a positive strip rate")
        if self.reference is not None and self.kind is not TrancheKind.IO:
            raise ValueError(f"{self.name}: only IO tranches take a reference")

    @property
    def investment(self) -> float:
        return self.notional * self.price

    @property
    def bears_principal(self) -> bool:
        return self.kind is not TrancheKind.IO
