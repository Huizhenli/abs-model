import json

import numpy as np
import pandas as pd

from absmodel import ScenarioConfig, StructuredSecurities, default_deal, run_simulation
from absmodel.cli import main


def test_workers_do_not_change_results(pool):
    deal = default_deal(pool.balance)
    a = run_simulation(pool, deal, n_sims=120, seed=7, workers=1, batch_size=40)
    b = run_simulation(pool, deal, n_sims=120, seed=7, workers=2, batch_size=40)
    for n in deal.names:
        np.testing.assert_array_equal(a.tranches[n].irr, b.tranches[n].irr)
    np.testing.assert_array_equal(a.pool_cum_net_loss, b.pool_cum_net_loss)


def test_seed_changes_results(pool):
    deal = default_deal(pool.balance)
    a = run_simulation(pool, deal, n_sims=50, seed=1)
    b = run_simulation(pool, deal, n_sims=50, seed=2)
    assert not np.array_equal(a.pool_cum_default, b.pool_cum_default)


def test_summary_shape_and_uneven_batches(pool):
    deal = default_deal(pool.balance)
    res = run_simulation(pool, deal, n_sims=70, seed=0, batch_size=30)   # 30+30+10
    assert res.n_sims == 70 and len(res.pool_cum_default) == 70
    s = res.summary()
    assert list(s.tranche) == deal.names
    assert {"mean_irr", "mean_dirr_bps", "rating", "avg_life_yrs", "p_loss"} <= set(s.columns)


def test_deal_json_round_trip(pool):
    deal = default_deal(pool.balance, turbo=True)
    assert StructuredSecurities.from_dict(json.loads(json.dumps(deal.to_dict()))) == deal


def test_cli_end_to_end(tmp_path, capsys):
    main(["gen", "--n", "30", "--seed", "2", "--out", str(tmp_path)])
    main(["run", "--loans", str(tmp_path / "sample_loans.csv"),
          "--deal", str(tmp_path / "sample_deal.json"), "--sims", "40"])
    out = capsys.readouterr().out
    assert "tranche" in out and "Pool losses" in out
