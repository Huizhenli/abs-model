import json

import numpy as np
import pandas as pd
import pytest

from absmodel import LoanKind, ScenarioConfig
from absmodel.assets import AssetKind
from absmodel.calibration import (calibrate_base_cdr, config_from_calibration, fit_short_rate,
                                  fit_value_index, load_config, mean_spread, monthly, read_fred)
from absmodel.scenarios import simulate_vasicek


def _fred_csv(path, name, dates, values):
    pd.DataFrame({"observation_date": dates, name: values}).to_csv(path, index=False)


def test_read_fred_handles_missing_marker(tmp_path):
    p = tmp_path / "X.csv"
    p.write_text("observation_date,X\n2020-01-01,1.5\n2020-02-01,.\n2020-03-01,2.5\n")
    s = read_fred(p)
    assert list(s.values) == [1.5, 2.5] and s.index[0] == pd.Timestamp("2020-01-01")


def test_weekly_to_monthly_mean():
    idx = pd.to_datetime(["2020-01-03", "2020-01-10", "2020-02-07"])
    m = monthly(pd.Series([1.0, 3.0, 5.0], index=idx))
    assert m.tolist() == [2.0, 5.0]


def test_fit_value_index_recovers_gbm():
    rng = np.random.default_rng(0)
    n, drift, vol = 12 * 400, 0.04, 0.06
    inc = (np.log1p(drift) - 0.5 * vol ** 2) / 12 + vol / np.sqrt(12) * rng.standard_normal(n)
    idx = pd.Series(100 * np.exp(np.cumsum(inc)), index=pd.date_range("1980-01-01", periods=n, freq="MS"))
    fit = fit_value_index(idx, "1980-01-01")
    assert fit["annual_vol"] == pytest.approx(vol, rel=0.1)
    assert fit["annual_drift"] == pytest.approx(drift, abs=0.01)


def test_fit_short_rate_uses_percent_and_returns_last_rate():
    rng = np.random.default_rng(1)
    r = simulate_vasicek(0.03, 0.5, 0.04, 0.01, 1, 3000, rng, floor=-1.0)[0]
    s = pd.Series(r * 100, index=pd.date_range("1900-01-01", periods=len(r), freq="MS"))
    fit = fit_short_rate(s, "1900-01-01")
    assert fit["theta"] == pytest.approx(0.04, abs=0.005)
    assert fit["r0"] == pytest.approx(r[-1])


def test_mean_spread_aligns_dates():
    d = pd.date_range("2000-01-01", periods=30, freq="MS")
    a, b = pd.Series(7.0, index=d), pd.Series(4.0, index=d[:20])
    out = mean_spread(a, b, "2000-01-01")
    assert out["spread"] == pytest.approx(0.03) and out["n_obs"] == 20


def test_calibrate_base_cdr_hits_target_and_reports_diagnostics():
    cfg = ScenarioConfig()
    kw = dict(n_loans=60, n_sims=60, iters=18)
    from absmodel.calibration import model_net_loss_rate
    target = 0.5 * model_net_loss_rate(cfg, LoanKind.AUTO, n_loans=60, n_sims=60)  # reachable by construction
    out = calibrate_base_cdr(LoanKind.AUTO, target, cfg, **kw)
    assert out["achieved_net_loss_rate"] == pytest.approx(target, rel=0.02)
    assert 0 < out["implied_loss_severity"] <= 1 and out["implied_annual_default_rate"] > 0
    assert out["base_cdr"] < cfg.base_cdr[LoanKind.AUTO]


def test_unreachable_target_is_an_error_not_a_silent_clip():
    with pytest.raises(ValueError, match="outside model range"):
        calibrate_base_cdr(LoanKind.AUTO, 5.0, ScenarioConfig(), n_loans=30, n_sims=20, iters=2)


def test_config_from_calibration_round_trip(tmp_path):
    cal = {
        "short_rate": {"r0": 0.05, "kappa": 0.2, "theta": 0.03, "sigma": 0.008},
        "home_price": {"annual_drift": 0.05, "annual_vol": 0.04},
        "market_spread": {"MORTGAGE": {"spread": 0.033}},
        "default_calibration": {"MORTGAGE": {"base_cdr": 0.02}},
    }
    cfg = config_from_calibration(cal)
    assert (cfg.r0, cfg.kappa, cfg.theta, cfg.sigma) == (0.05, 0.2, 0.03, 0.008)
    assert cfg.market_spread[LoanKind.MORTGAGE] == 0.033
    assert cfg.market_spread[LoanKind.AUTO] == ScenarioConfig().market_spread[LoanKind.AUTO]  # untouched
    assert cfg.base_cdr[LoanKind.MORTGAGE] == 0.02
    assert cfg.base_cdr[LoanKind.AUTO] == ScenarioConfig().base_cdr[LoanKind.AUTO]
    assert cfg.asset_params[AssetKind.PRIMARY_HOME].annual_drift == 0.05
    assert cfg.asset_params[AssetKind.CAR] == ScenarioConfig().asset_params[AssetKind.CAR]
    # vacation homes keep their placeholder vol ratio to primary homes
    assert cfg.asset_params[AssetKind.VACATION_HOME].annual_vol == pytest.approx(0.04 * 0.10 / 0.06)
    p = tmp_path / "c.json"
    p.write_text(json.dumps(cal))
    assert load_config(p) == cfg
