import numpy as np
import pytest

from absmodel import calibrate_vasicek
from absmodel.scenarios import simulate_vasicek


def test_vasicek_calibration_recovers_parameters():
    rng = np.random.default_rng(0)
    path = simulate_vasicek(0.03, 0.4, 0.04, 0.01, 1, 6000, rng, floor=-1.0)[0]
    est = calibrate_vasicek(path)
    assert est["theta"] == pytest.approx(0.04, abs=0.004)
    assert est["kappa"] == pytest.approx(0.4, abs=0.15)
    assert est["sigma"] == pytest.approx(0.01, rel=0.1)


def test_calibration_rejects_trending_series():
    with pytest.raises(ValueError):
        calibrate_vasicek(np.linspace(0.01, 0.05, 100))
    with pytest.raises(ValueError):
        calibrate_vasicek([0.01] * 5)


def test_rates_floored():
    rng = np.random.default_rng(1)
    r = simulate_vasicek(0.001, 0.1, 0.0, 0.05, 50, 120, rng, floor=0.0)
    assert (r >= 0).all()
