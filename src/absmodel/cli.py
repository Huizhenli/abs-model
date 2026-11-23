"""Command line interface: ``absmodel gen`` and ``absmodel run``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .calibration import load_config
from .data import default_deal, generate_loan_tape
from .liabilities import StructuredSecurities
from .loans import LoanPool
from .simulation import run_simulation
from .timing import Timer


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="absmodel", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen", help="generate a synthetic loan tape and default deal")
    g.add_argument("--n", type=int, default=500)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", type=Path, default=Path("data"))

    r = sub.add_parser("run", help="run the Monte Carlo and print the tranche summary")
    r.add_argument("--loans", type=Path, required=True)
    r.add_argument("--deal", type=Path, help="deal JSON (default: built-in 3-tranche deal)")
    r.add_argument("--config", type=Path, help="calibration JSON (see scripts/calibrate.py)")
    r.add_argument("--sims", type=int, default=1000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--batch-size", type=int, default=250)

    a = p.parse_args(argv)
    if a.cmd == "gen":
        a.out.mkdir(parents=True, exist_ok=True)
        pool = generate_loan_tape(a.n, a.seed)
        pool.to_csv(a.out / "sample_loans.csv")
        (a.out / "sample_deal.json").write_text(
            json.dumps(default_deal(pool.balance).to_dict(), indent=2) + "\n")
        print(f"wrote {len(pool)} loans (${pool.balance:,.0f}) and a deal to {a.out}/")
        return

    pool = LoanPool.from_csv(a.loans)
    deal = (StructuredSecurities.from_dict(json.loads(a.deal.read_text()))
            if a.deal else default_deal(pool.balance))
    with Timer("simulation") as t:
        res = run_simulation(pool, deal, load_config(a.config) if a.config else None, n_sims=a.sims, seed=a.seed,
                             workers=a.workers, batch_size=a.batch_size)
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(f"Pool: {len(pool)} loans, ${pool.balance:,.0f}, WAC {pool.wac:.2%}, WAM {pool.wam:.0f}m")
    print(f"{a.sims} simulations, seed {a.seed}, {a.workers} worker(s): {t.elapsed:.1f}s\n")
    print(res.summary().round(4).to_string(index=False))
    print("\nPool losses:", {k: f"{v:.2%}" for k, v in res.pool_summary().items()})


if __name__ == "__main__":
    main()
