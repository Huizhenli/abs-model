"""Monte Carlo driver (serial or parallel).

Scenarios are split into fixed-size batches, each seeded from a spawned
``SeedSequence``. Results therefore depend only on ``(seed, n_sims, batch_size)`` and
NOT on the number of worker processes.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cashflows import pool_horizon, simulate_pool
from .liabilities import StructuredSecurities, TrancheKind
from .loans import LoanPool
from .metrics import TrancheMetrics, rating_from_dirr, tranche_metrics
from .scenarios import ScenarioConfig, generate_scenarios
from .waterfall import run_waterfall


@dataclass(frozen=True)
class SimulationResult:
    deal: StructuredSecurities
    n_sims: int
    tranches: dict[str, TrancheMetrics]
    pool_cum_default: np.ndarray    # (S,) defaulted balance / initial balance
    pool_cum_net_loss: np.ndarray   # (S,) net loss / initial balance
    residual_total: np.ndarray      # (S,) total cash released to the residual holder

    def summary(self) -> pd.DataFrame:
        rows = []
        for t in self.deal.tranches:
            m = self.tranches[t.name]
            dirr_mean = float(np.nanmean(m.dirr_bps)) if not np.all(np.isnan(m.dirr_bps)) else np.nan
            if t.kind is TrancheKind.STANDARD and t.price == 1.0:
                p_loss = float(np.mean(m.dirr_bps > 1e-6))
            else:
                p_loss = float(np.mean(m.principal_loss > 1e-6))
            rows.append({
                "tranche": t.name, "kind": t.kind.value, "notional": t.notional,
                "coupon": t.rate, "price": t.price,
                "mean_irr": float(np.mean(m.irr)),
                "irr_p5": float(np.percentile(m.irr, 5)),
                "mean_dirr_bps": dirr_mean,
                "rating": rating_from_dirr(dirr_mean),
                "avg_life_yrs": float(np.nanmean(m.avg_life)) if not np.all(np.isnan(m.avg_life)) else np.nan,
                "p_loss": p_loss,
                "mean_principal_loss": float(np.mean(m.principal_loss)),
                "mean_payoff_month": float(np.nanmean(m.payoff_month)) if not np.all(np.isnan(m.payoff_month)) else np.nan,
            })
        return pd.DataFrame(rows)

    def pool_summary(self) -> dict:
        return {
            "mean_cum_default": float(self.pool_cum_default.mean()),
            "mean_cum_net_loss": float(self.pool_cum_net_loss.mean()),
            "p95_cum_net_loss": float(np.percentile(self.pool_cum_net_loss, 95)),
            "p99_cum_net_loss": float(np.percentile(self.pool_cum_net_loss, 99)),
        }


def _run_batch(args):
    pool, deal, cfg, n, seed_seq = args
    rng = np.random.default_rng(seed_seq)
    T = pool_horizon(pool, cfg)
    scen = generate_scenarios(cfg, n, T, rng)
    cf = simulate_pool(pool, scen, cfg, rng)
    wf = run_waterfall(deal, cf)
    metrics = {t.name: tranche_metrics(t, wf) for t in deal.tranches}
    bal0 = pool.balance
    return (
        metrics,
        cf.default_balance.sum(1) / bal0,
        cf.net_loss.sum(1) / bal0,
        wf.residual.sum(1),
    )


def run_simulation(pool: LoanPool, deal: StructuredSecurities,
                   cfg: ScenarioConfig | None = None, n_sims: int = 1000,
                   seed: int = 0, workers: int = 1, batch_size: int = 250) -> SimulationResult:
    if n_sims <= 0 or batch_size <= 0 or workers <= 0:
        raise ValueError("n_sims, batch_size and workers must be positive")
    cfg = cfg or ScenarioConfig()
    sizes = [batch_size] * (n_sims // batch_size) + ([n_sims % batch_size] if n_sims % batch_size else [])
    seeds = np.random.SeedSequence(seed).spawn(len(sizes))
    jobs = [(pool, deal, cfg, n, s) for n, s in zip(sizes, seeds)]

    if workers == 1 or len(jobs) == 1:
        results = [_run_batch(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_run_batch, jobs))

    merged: dict[str, TrancheMetrics] = {}
    for t in deal.tranches:
        parts = [r[0][t.name] for r in results]
        merged[t.name] = TrancheMetrics(
            t.name,
            *(np.concatenate([getattr(p, f) for p in parts])
              for f in ("irr", "dirr_bps", "avg_life", "payoff_month", "principal_loss")),
        )
    return SimulationResult(
        deal=deal, n_sims=n_sims, tranches=merged,
        pool_cum_default=np.concatenate([r[1] for r in results]),
        pool_cum_net_loss=np.concatenate([r[2] for r in results]),
        residual_total=np.concatenate([r[3] for r in results]),
    )
