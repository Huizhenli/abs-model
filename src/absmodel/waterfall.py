"""Cash waterfall: pool collections -> tranches, reserve account, residual.

Priority each month (vectorised over scenarios):
  1. Reserve draw to cover any interest shortfall.
  2. Interest to tranches in seniority order (unpaid interest carries forward,
     without compounding).
  3. Reserve top-up to its target.
  4. Principal, from principal collections (plus all remaining excess if ``turbo``),
     sequentially or pro rata across principal-bearing tranches.
  5. Anything left is released to the residual holder.
When no further pool cash can arrive, the reserve is released to principal.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cashflows import PoolCashflows
from .liabilities import PaydownMode, StructuredSecurities, TrancheKind

_EPS = 1e-9


@dataclass(frozen=True)
class WaterfallResult:
    names: list[str]
    interest_paid: dict[str, np.ndarray]    # each (S, T)
    principal_paid: dict[str, np.ndarray]
    end_balance: dict[str, np.ndarray]
    interest_shortfall: dict[str, np.ndarray]  # unpaid interest carried at month end
    reserve_balance: np.ndarray             # (S, T) month-end
    residual: np.ndarray                    # (S, T)

    def cash(self, name: str) -> np.ndarray:
        return self.interest_paid[name] + self.principal_paid[name]


def run_waterfall(deal: StructuredSecurities, cf: PoolCashflows) -> WaterfallResult:
    S, T = cf.interest.shape
    tr = list(deal.tranches)
    K = len(tr)
    names = deal.names
    idx = {t.name: i for i, t in enumerate(tr)}

    bal = np.array([[t.notional if t.bears_principal else 0.0 for t in tr]] * S, dtype=float)  # (S,K)
    carry = np.zeros((S, K))
    reserve = np.full(S, deal.reserve_initial)

    ip = np.zeros((K, S, T)); pp = np.zeros((K, S, T)); eb = np.zeros((K, S, T)); sf = np.zeros((K, S, T))
    res_bal = np.zeros((S, T)); resid = np.zeros((S, T))

    total_flow = cf.interest + cf.principal_collections
    # Cash still to arrive strictly after month t (for the end-of-deal reserve release).
    after = np.concatenate([np.cumsum(total_flow[:, ::-1], axis=1)[:, ::-1][:, 1:], np.zeros((S, 1))], axis=1)
    principal_idx = [i for i, t in enumerate(tr) if t.bears_principal]

    for t in range(T):
        # --- interest due ---
        due = carry.copy()
        for i, x in enumerate(tr):
            if x.kind is TrancheKind.IO:
                base = cf.beginning_balance[:, t] if x.reference is None else bal[:, idx[x.reference]]
                due[:, i] += x.rate / 12.0 * base
            elif x.kind is TrancheKind.STANDARD:
                due[:, i] += x.rate / 12.0 * bal[:, i]

        avail = total_flow[:, t].copy()
        princ_cap = cf.principal_collections[:, t]

        # 1. reserve draw for interest shortfall
        draw = np.minimum(reserve, np.maximum(due.sum(1) - avail, 0.0))
        reserve -= draw
        avail += draw

        # 2. interest, senior first
        for i in range(K):
            pay = np.minimum(due[:, i], avail)
            avail -= pay
            ip[i, :, t] = pay
            carry[:, i] = due[:, i] - pay

        # 3. reserve top-up
        topup = np.minimum(np.maximum(deal.reserve_target - reserve, 0.0), avail)
        reserve += topup
        avail -= topup

        # release reserve once no more pool cash can arrive
        done = after[:, t] <= _EPS
        release = np.where(done, reserve, 0.0)
        reserve -= release
        avail += release
        princ_cap = princ_cap + release

        # 4. principal
        pbudget = avail.copy() if deal.turbo else np.minimum(avail, princ_cap)
        if deal.mode is PaydownMode.SEQUENTIAL:
            for i in principal_idx:
                pay = np.minimum(bal[:, i], pbudget)
                pbudget -= pay
                avail -= pay
                bal[:, i] -= pay
                pp[i, :, t] = pay
        else:
            tot = bal[:, principal_idx].sum(1)
            total_pay = np.minimum(pbudget, tot)
            with np.errstate(divide="ignore", invalid="ignore"):
                w = np.where(tot[:, None] > 0, bal[:, principal_idx] / tot[:, None], 0.0)
            for j, i in enumerate(principal_idx):
                pay = total_pay * w[:, j]
                pp[i, :, t] = pay
                bal[:, i] -= pay
            avail -= total_pay

        bal[bal < _EPS] = 0.0
        eb[:, :, t] = bal.T
        sf[:, :, t] = carry.T
        res_bal[:, t] = reserve
        resid[:, t] = avail  # 5. residual

    return WaterfallResult(
        names=names,
        interest_paid={n: ip[idx[n]] for n in names},
        principal_paid={n: pp[idx[n]] for n in names},
        end_balance={n: eb[idx[n]] for n in names},
        interest_shortfall={n: sf[idx[n]] for n in names},
        reserve_balance=res_bal,
        residual=resid,
    )
