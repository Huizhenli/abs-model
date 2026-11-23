"""The structured security: an ordered set of tranches plus credit enhancement."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .tranche import Tranche, TrancheKind


class PaydownMode(str, Enum):
    SEQUENTIAL = "sequential"   # principal to the most senior tranche first
    PRO_RATA = "pro_rata"       # principal shared in proportion to balances


@dataclass(frozen=True)
class StructuredSecurities:
    tranches: tuple[Tranche, ...]
    mode: PaydownMode = PaydownMode.SEQUENTIAL
    reserve_initial: float = 0.0   # cash funded at close (not from the pool)
    reserve_target: float = 0.0    # replenished from excess cash before principal
    turbo: bool = False            # route excess spread to principal (builds OC)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tranches", tuple(self.tranches))
        names = [t.name for t in self.tranches]
        if not names:
            raise ValueError("need at least one tranche")
        if len(set(names)) != len(names):
            raise ValueError("tranche names must be unique")
        for t in self.tranches:
            if t.reference is not None:
                ref = next((x for x in self.tranches if x.name == t.reference), None)
                if ref is None or not ref.bears_principal:
                    raise ValueError(f"{t.name}: reference {t.reference!r} is not a principal-bearing tranche")
        if not any(t.bears_principal for t in self.tranches):
            raise ValueError("need at least one principal-bearing tranche")
        if self.reserve_initial < 0 or self.reserve_target < 0:
            raise ValueError("reserve amounts must be non-negative")

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tranches]

    @property
    def principal_notional(self) -> float:
        return sum(t.notional for t in self.tranches if t.bears_principal)

    def __getitem__(self, name: str) -> Tranche:
        for t in self.tranches:
            if t.name == name:
                return t
        raise KeyError(name)

    # ---- (de)serialisation for the CLI -----------------------------------
    @classmethod
    def from_dict(cls, d: dict) -> "StructuredSecurities":
        tr = tuple(
            Tranche(
                name=x["name"], notional=float(x["notional"]), rate=float(x.get("rate", 0.0)),
                kind=TrancheKind(x.get("kind", "standard")), price=float(x.get("price", 1.0)),
                reference=x.get("reference"),
            )
            for x in d["tranches"]
        )
        return cls(
            tr, PaydownMode(d.get("mode", "sequential")),
            float(d.get("reserve_initial", 0.0)), float(d.get("reserve_target", 0.0)),
            bool(d.get("turbo", False)),
        )

    def to_dict(self) -> dict:
        return {
            "mode": self.mode.value, "reserve_initial": self.reserve_initial,
            "reserve_target": self.reserve_target, "turbo": self.turbo,
            "tranches": [
                {"name": t.name, "notional": t.notional, "rate": t.rate, "kind": t.kind.value,
                 "price": t.price, **({"reference": t.reference} if t.reference else {})}
                for t in self.tranches
            ],
        }
