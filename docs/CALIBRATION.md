# Calibration

`scripts/fetch_fred.py` downloads public FRED series; `scripts/calibrate.py` fits the model and writes
`data/calibration.json` (values below are copied from that file; calibrated 2026-11-23, window starts 1991-01).
Load it with `absmodel.calibration.load_config("data/calibration.json")` or `absmodel run --config ...`.

## What was fitted, from what

| Parameter | Value | Source series / method | Sample |
|---|---|---|---|
| Short rate: mean reversion `kappa` | 0.085 /yr | `TB3MS` 3-month T-bill; AR(1) OLS (Vasicek) | 1991-01 to 2026-10, 430 monthly obs |
| Short rate: long-run mean `theta` | 1.88% | same | same |
| Short rate: vol `sigma` | 0.65% /yr | same | same |
| Short rate: start `r0` | 4.05% | last `TB3MS` observation (2026-10) | |
| Home-price drift / vol | 4.52% / 5.78% per yr | `CSUSHPINSA` Case-Shiller national; year-on-year log changes | 1991-01 to 2026-08, 416 obs |
| Mortgage market spread over short rate | 3.31% (sd 1.09%) | `MORTGAGE30US` minus `TB3MS` | 430 monthly obs |
| Auto market spread over short rate | 4.41% (sd 1.05%) | `TERMCBAUTO48NS` minus `TB3MS` | 143 obs |
| Mortgage base CDR | 6.74% | solved so the model's net loss rate equals the target below | |
| Target: mortgage net charge-off rate | 0.350% /yr | `CORSFRMACBS`, mean over sample | 1991-Q1 to 2026-Q1, 142 quarters |

The solved CDR reproduces the target (model 0.3502% vs 0.3502%). It implies an annual default rate of
**2.95%** of balance and a loss severity of **11.9%**.

## What this does NOT establish

- **Frequency and severity are not separately identified.** A charge-off rate is frequency x severity.
  The model's severity (11.9%) comes from its recovery assumptions (LTV, 80% liquidation value, and an
  *assumed* 10% carrying cost). My expectation (unsourced) is that real mortgage liquidation severities are
  higher than that, which would mean the implied default frequency is overstated. Pinning this down needs
  loan-level data (e.g. Freddie Mac Single-Family Loan-Level Dataset, free with registration), which was not used.
- **Vasicek fit is crude.** The sample includes the 2009-2015 near-zero-rate period, so `theta` (1.9%) sits well below
  today's 4.05% and the simulated rate paths drift down on average. AR(1) OLS also biases `kappa` upward-slow in small samples.
- **Case-Shiller is smoothed**, so year-on-year vol is used; it is a national index, not a loan-level collateral value.
  Vacation-home drift and vol keep their placeholder differences relative to primary homes.
- **Charge-off data is for bank-held loans** (Federal Reserve, all commercial banks), which are not the same population
  as securitised pools.
- **Not calibrated (still placeholders):** auto default level (FRED has no auto-specific charge-off series; the
  consumer-loan series `CORCACBS` is dominated by credit cards and was deliberately not used), prepayment speeds
  (mortgage 6% CPR with a 30-month ramp is the 100% PSA convention, not a fit), refinancing sensitivity,
  credit-score and LTV effects, macro-factor volatility and loadings, car depreciation, recovery rates and lags,
  and the synthetic loan tape's distributions.
- **Mortgage delinquency** (`DRSFRMACBS`, mean 3.72%) and consumer charge-offs (mean 2.52%) were downloaded and are
  recorded in `data/calibration.json` for reference but not used in any fit.
- **Rating table not verified.** Moody's documents refused automated access (HTTP 403), so `DIRR_TABLE` in
  `metrics.py` is still from memory. If you provide the official table, replace it and re-run.

## Reproduce

```bash
python scripts/fetch_fred.py        # writes data/fred/*.csv (git-ignored; third-party data)
python scripts/calibrate.py         # writes data/calibration.json (~1 min)
```
