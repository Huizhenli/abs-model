# absmodel: Monte Carlo ABS waterfall model

A compact Python model of an asset-backed security. A pool of auto loans and mortgages
backs a stack of tranches; Monte Carlo simulation pushes the pool's cash flows through a
payment waterfall and reports each tranche's **IRR, Average Life, DIRR (reduction in
yield) and an implied rating**.

The methodology follows the structure of a classic ABS case study (loan pool -> simulation
-> waterfall -> tranche metrics -> rating). This is an independent, modernised
implementation: vectorised NumPy, reproducible seeding, packaging and tests.

> **Status: a modelling framework, partly calibrated.** Rates, home prices, market spreads and the mortgage default
> level are fitted to public FRED data ([docs/CALIBRATION.md](docs/CALIBRATION.md)). Auto defaults, prepayment
> speeds, credit-score/LTV effects and recoveries are still placeholders, and the DIRR-to-rating table is unverified
> (see [Limitations](#limitations)). Do not use the output for investment decisions.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,plot]"

absmodel gen --n 500 --seed 1 --out data       # synthetic loan tape + default deal
absmodel run --loans data/sample_loans.csv --deal data/sample_deal.json --sims 1000 --workers 4
python examples/demo.py --plot                 # base vs stress vs turbo vs pro rata
pytest                                         # 44 tests

python scripts/fetch_fred.py && python scripts/calibrate.py   # refit to latest public data
absmodel run --loans data/sample_loans.csv --config data/calibration.json --sims 1000
```

```python
from absmodel import generate_loan_tape, default_deal, ScenarioConfig, run_simulation

pool = generate_loan_tape(500, seed=11)
deal = default_deal(pool.balance)
res = run_simulation(pool, deal, ScenarioConfig(), n_sims=2000, seed=42, workers=4)
print(res.summary())
```

When using `workers > 1` from a script, keep the call under `if __name__ == "__main__":`
(macOS/Windows start worker processes by importing the script).

## How it works

1. **Pool** (`loans/`, `assets/`): fixed and variable-rate auto loans and mortgages, each
   secured by an asset (car, primary home, vacation home).
2. **Scenarios** (`scenarios/`): each Monte Carlo path has a Vasicek short-rate path, a
   systematic macro factor (scales defaults, lowers house-price drift) and a collateral
   value index per asset class. `calibrate_vasicek` fits the rate model to a series you supply.
3. **Pool cash flows** (`cashflows.py`): every month each loan defaults, prepays in full,
   or pays as scheduled (competing risks). Prepayment depends on seasoning and refinancing
   incentive (coupon vs market rate); default depends on seasoning, credit score, current
   LTV, the macro factor and, for variable loans, payment shock. Defaulted loans
   recover `min(balance, collateral value x recovery rate)` after a lag.
4. **Waterfall** (`waterfall.py`): reserve draw -> interest by seniority (shortfalls carry
   forward) -> reserve top-up -> principal (sequential or pro rata; optional turbo that
   sweeps excess spread into principal) -> residual. Standard, interest-only and
   principal-only tranches are supported.
5. **Metrics** (`metrics.py`): effective-annual IRR, Average Life, time to payoff, principal
   loss, DIRR in bps and a rating from the expected DIRR.
6. **Simulation** (`simulation.py`): batches of scenarios, each seeded from a spawned
   `SeedSequence`, optionally across processes. **Results depend on the seed, not on the
   number of workers** (tested).

```
src/absmodel/
  assets/  loans/  liabilities/  scenarios/  data/
  cashflows.py  waterfall.py  metrics.py  simulation.py  calibration.py  timing.py  cli.py
scripts/  (fetch_fred.py, calibrate.py)
tests/  examples/  data/  docs/
```

## Example results

500-loan synthetic pool, 2,000 simulations, seed 42 (`examples/demo.py`), using the **calibrated**
configuration (`data/calibration.json`, see [docs/CALIBRATION.md](docs/CALIBRATION.md)). Deal: A 70% @ 4.5%,
B 12% @ 6.0%, C 8% @ 8.5% (10% overcollateralisation, 1% reserve target).

| case | tranche | mean IRR | mean DIRR (bps) | rating | avg life (yrs) | P(loss) |
|---|---|---|---|---|---|---|
| base | A / B / C | 4.59% / 6.14% / 8.75% | 0.00 / 2.70 / 9.02 | Aaa / A1 / A3 | 4.6 / 12.4 / 16.9 | 0.05% / 1.6% / 3.7% |
| defaults x4 | A / B / C | 4.59% / 6.09% / 8.03% | 0.00 / 8.05 / 81.2 | Aaa / A2 / Ba2 | 3.3 / 9.5 / 14.6 | 0% / 7.0% / 29.0% |
| defaults x4, collateral -30% | A / B / C | 3.92% / 0.38% / 2.32% | 67.9 / 578 / 652 | Ba1 / Caa1 / Caa1 | 3.1 / 12.2 / 19.4 | 48% / 83% / 92% |
| same, with turbo | A / B / C | 3.93% / 0.48% / 2.43% | 66.4 / 569 / 641 | Ba1 / Caa1 / Caa1 | 3.1 / 11.8 / 17.6 | 47% / 80% / 87% |
| same, pro rata | A / B / C | 2.23% / 3.81% / 6.99% | 237 / 236 / 185 | B3 / B3 / B2 | 4.1 each | 78% each |

Pool net loss (share of initial balance): base mean 2.6% / p99 11.3%; defaults x4 mean 5.9%; severe mean 14.9% / p99 27.0%.
Mean IRRs can sit above the nominal coupons because yields are quoted effective-annual (a 4.5% monthly-pay coupon is 4.59% effective).

**Effect of calibration.** With the earlier placeholder assumptions (`python examples/demo.py --placeholder`)
the same deal looked much safer: base pool loss 0.72% and ratings A / B / C of Aaa / Aa1 / Aa2. Calibrating the mortgage
default level to observed bank charge-offs raised base pool loss to 2.6% and moved B and C to A1 / A3. This shows how much
the output depends on assumptions; it does not mean the calibrated numbers are right (see Limitations).

The ordering is sensible: seniors lose less, turbo protects juniors and shortens life, pro rata moves loss from juniors to the
senior and equalises life. The severe case is harsh enough that even the senior tranche is impaired (mean DIRR 68 bps).

![results](docs/results.png)

### Parallel speed-up

4,000 simulations, 500 loans, 8-core Apple-silicon laptop (`examples/benchmark.py`):

| workers | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| seconds | 47.6 | 27.1 | 15.5 | 12.9 |
| speed-up | 1.00x | 1.76x | 3.08x | 3.68x |

Gains flatten as workers approach the core count; measure on your own hardware.

## Using your own data

- **Loan tape:** a CSV with columns `loan_id, kind (AUTO|MORTGAGE), balance, rate, term, age,
  asset_value, asset_kind (CAR|PRIMARY_HOME|VACATION_HOME), credit_score, variable, spread`.
  Load with `LoanPool.from_csv`.
- **Deal:** a JSON file (see `data/sample_deal.json`) or `StructuredSecurities(...)` in code.
- **Assumptions:** override `ScenarioConfig` fields (CDR/CPR curves, refinancing sensitivity,
  Vasicek parameters, stress knobs), or refit everything with `scripts/calibrate.py`.

## Limitations

- **Partly calibrated.** See [docs/CALIBRATION.md](docs/CALIBRATION.md) for exactly what was fitted and what was not.
  Not calibrated: auto default level, prepayment speeds, LTV/credit-score effects, macro loadings, recoveries, car
  depreciation, and the synthetic tape's distributions. Loan-level data (e.g. Freddie Mac, free with registration)
  was not used.
- **Frequency vs severity.** The mortgage default level is solved against a charge-off rate, which is frequency x
  severity. The model's implied severity is only ~12%, so the implied default frequency (~3%/yr) is probably
  overstated. Treat the calibrated losses as a conservative-by-construction placeholder, not a forecast.
- **Rating table unverified.** `DIRR_TABLE` in `metrics.py` was entered from memory of the commonly cited idealised
  table; Moody's documents refused automated access (HTTP 403) so it could not be checked. Replace it with the official
  values before relying on ratings. The rating is a mapping from expected DIRR, not an agency rating.
- **`default_scale` stresses frequency, not severity.** Raising it moves defaults earlier, while collateral still
  covers the loan, so loss per defaulted dollar can fall and tail losses can even decrease. Use `value_shock` (and the
  macro factor) to stress severity.
- **Simplifications:** whole-loan default/prepayment (no partial prepayment), monthly rate reset for variable loans, a
  single macro factor, no servicing fees or delinquency states, no rate-dependent tranche coupons. DIRR is defined only
  for standard tranches bought at par. Pro-rata runs show identical Average Life across tranches by construction.

## License

MIT, see [LICENSE](LICENSE). The model is provided for education and research, without warranty; see Limitations before relying on any output.
