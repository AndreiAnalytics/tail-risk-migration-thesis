# Tail Risk in Bitcoin and AI Equities

Bachelor thesis, WU Vienna, 2026. Andrei Mija, supervised by Bettina Grün
(Institute for Statistics and Mathematics). Full text: [main_final.pdf](main_final.pdf).

Did the tail risk that used to sit in crypto move into AI stocks? I fit a
score-driven Student-t volatility model to hourly returns on Bitcoin, NVDA, AMD
and QQQ (127,694 bars, 2018-2025) and read its degrees-of-freedom parameter as a
tail-class fingerprint for each asset in each era.

## What came out

On the raw hourly grid it looks like a clean yes. NVDA is significantly
lighter-tailed than Bitcoin in the crypto era (2018-2021) and becomes
statistically indistinguishable from it in the AI era (2022-2025).

That grid leaves out the intraday volatility cycle, and the fitted densities are
rejected in every equity cell, so the convergence is worth one more test. Put
the hour-of-day pattern into the variance recursion and the headline reverses:
the specification now holds in seven of eight cells, Bitcoin stays separated
from NVDA (p = 0.008), and the equity that actually shares its tail class is
AMD. The convergence was mostly the shape of the trading day.

What survives is directional and on the clock. A bottom-decile Bitcoin move
while the equity market is closed raises the odds of an NVDA opening-hour tail
event by a factor of about eight in the AI era. Co-crash dependence, on the
other hand, is not a crypto story: it spiked with the 2022 macro drawdown, and
when the Ethereum Merge ended NVDA's one fundamental link to crypto (GPU mining
demand) on a known date, the dependence record barely moved.

In risk-manager units, Bitcoin's average 5% expected shortfall fell from 1.93
times NVDA's in the crypto era to 0.96 in the AI era, while staying at 2.21
against QQQ. Roughly three quarters of that survives standardising out the
volatility level.

## Method

- Data: NYSE TAQ millisecond trades (about 2 billion) aggregated to hourly VWAP
  bars and back-adjusted for the two NVDA splits; Bitcoin hourly bars from the
  Binance API.
- GAS-t filter and log-likelihood written from scratch and JIT-compiled with
  numba, fit per asset-era cell from a 240-start Nelder-Mead grid. The
  estimator is checked by simulation recovery and cross-checked against the
  `arch` package on GARCH(1,1)-t.
- Inference: likelihood-ratio tests on a shared nu, profile-likelihood
  intervals, sup-F permutation tests for the break dates.
- Risk model, walk-forward on the last 30% of each era: the parametric t
  quantile over-violates in the six equity cells, a GPD tail fixes three of
  eight, and rolling filtered historical simulation passes Kupiec in all eight
  (p = 0.27-0.91) with expected shortfall consistent under a McNeil-Frey
  bootstrap. Violations still cluster: Christoffersen independence fails in
  seven of eight.
- Dependence: Clayton lower-tail dependence on daily returns, co-exceedance
  logits for the overnight channel, Hill index as a nonparametric check.
- Every fit and every LR test is logged as an MLflow run, so the eight cells
  can be compared without rereading the console output.

## Running it

`replicability/` is self-contained and needs no WRDS account:

    pip install -r replicability/requirements.txt
    python replicability/02_parameter_estimation.py      # ~15 min, writes gas_parameters.csv
    jupyter notebook replicability/03_empirical_summary.ipynb
    mlflow ui --backend-store-uri sqlite:///replicability/mlflow.db

Step 2 reproduces Table 4.1 and seeds the notebook, which produces every
Chapter 4 table and figure (a few hours end to end). Both notebooks are stored
with the output of a complete run, so the package can also just be read.

The raw TAQ trades are licensed and cannot be redistributed, so
`replicability/Data/` holds the aggregated hourly bars instead and
`01_data_aggregation.ipynb` documents the extraction for anyone with a
subscription. `replicability/README.md` covers the rest: the estimator checks,
the Student-t scaling convention, and the AMD cell whose likelihood has two
optima.

## Limits

Four assets, not a cross-section. The mechanism is identified by elimination
rather than from flow data. The era split is calendar-based and the break dates
are estimated post hoc. The distributional result holds at the hourly horizon
and should be quoted with it.
