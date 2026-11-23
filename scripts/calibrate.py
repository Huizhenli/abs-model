"""Fit ScenarioConfig parameters to FRED series and write data/calibration.json.

Usage:  python scripts/fetch_fred.py && python scripts/calibrate.py
"""
import json
import sys
from datetime import date
from pathlib import Path

from absmodel.calibration import (calibrate_base_cdr, config_from_calibration, fit_short_rate,
                                  fit_value_index, mean_rate, mean_spread, read_fred)
from absmodel.loans import LoanKind

START = "1991-01-01"   # common start: PMMS/NCO series begin ~1991; avoids pre-1990 rate regime


def main(fred_dir: Path = Path("data/fred"), out: Path = Path("data/calibration.json")) -> None:
    R = lambda sid: read_fred(fred_dir / f"{sid}.csv")  # noqa: E731
    cal: dict = {"meta": {"calibrated_on": str(date.today()), "window_start": START,
                          "source": "FRED (Federal Reserve Bank of St. Louis) public CSV series"}}
    cal["short_rate"] = {"series": "TB3MS", **fit_short_rate(R("TB3MS"), START)}
    cal["home_price"] = {"series": "CSUSHPINSA", **fit_value_index(R("CSUSHPINSA"), START)}
    cal["market_spread"] = {
        "MORTGAGE": {"series": "MORTGAGE30US - TB3MS", **mean_spread(R("MORTGAGE30US"), R("TB3MS"), START)},
        "AUTO": {"series": "TERMCBAUTO48NS - TB3MS", **mean_spread(R("TERMCBAUTO48NS"), R("TB3MS"), START)},
    }
    cal["observed_loss_rates"] = {
        "mortgage_net_charge_off": {"series": "CORSFRMACBS", **mean_rate(R("CORSFRMACBS"), START)},
        "mortgage_delinquency_not_used": {"series": "DRSFRMACBS", **mean_rate(R("DRSFRMACBS"), START)},
        "consumer_net_charge_off_not_used": {"series": "CORCACBS", **mean_rate(R("CORCACBS"), START)},
    }
    # Default level: mortgages only (no auto-specific series available; see docs/CALIBRATION.md).
    cfg = config_from_calibration(cal)
    target = cal["observed_loss_rates"]["mortgage_net_charge_off"]["mean"]
    print("solving mortgage base CDR for net loss rate", target, "...", flush=True)
    cal["default_calibration"] = {"MORTGAGE": calibrate_base_cdr(LoanKind.MORTGAGE, target, cfg)}
    cal["uncalibrated_placeholders"] = [
        "auto default level (no auto-specific charge-off series on FRED)",
        "prepayment speeds (base_cpr: mortgage = 100% PSA convention, auto = placeholder)",
        "refinancing sensitivity, credit-score and LTV effects, macro_sigma, macro_beta",
        "car depreciation, recovery rates and lags, vacation-home dynamics",
        "loan-tape characteristics of the synthetic generator",
    ]
    out.write_text(json.dumps(cal, indent=2) + "\n")
    print(json.dumps({k: cal[k] for k in ("short_rate", "home_price", "default_calibration")}, indent=2))


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:]))
