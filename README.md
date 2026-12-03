# Tail Risk in Bitcoin and AI Equities

Bachelor thesis, WU Vienna, 2026. Andrei Mija, supervised by Bettina Grün
(Institute for Statistics and Mathematics). Full text: [main_final.pdf](main_final.pdf).

Has the speculative capital that formerly concentrated in cryptocurrency markets
moved and carried its tail risk into AI-sector equities, and if so, is the
convergence due to co-movement or to a change in the equities' own return
distributions?

Using hourly returns on Bitcoin, Nvidia, AMD and the Nasdaq-100 ETF over
2018-2025 (127,694 bars), I treat the degrees-of-freedom parameter of a
score-driven Student-t model as a tail-class fingerprint for each asset and era.

## What came out

The two questions receive different answers. The shape of the hourly loss
distribution converged; the tendency to crash at the same time did not.

On the raw hourly grid the fingerprints appear to converge: NVDA, significantly
lighter-tailed than Bitcoin in the crypto era, becomes statistically
indistinguishable from it in the AI era. That grid, however, leaves the
deterministic intraday volatility cycle unmodelled, and the fitted densities are
rejected in every equity cell. Once the cycle enters the variance recursion, the
specification is adequate in seven of the eight cells, and the convergence is not
where it first appeared: Bitcoin remains separated from NVDA in the AI era
(p = 0.008), and the equity that shares its tail class is AMD.

Under a backtested filtered-historical-simulation model, Bitcoin's expected
shortfall fell from 1.93 times NVDA's to 0.96 times. NVDA's tail risk appears to
be concentrated in the discontinuities of the trading day, in overnight gaps, the
premarket and the open; its trading process, however, does not seem to have taken
on Bitcoin's character.

The dependence between the two markets behaves differently. The Ethereum Merge of
September 2022 ended NVDA's one fundamental link to crypto, GPU mining demand, on
a known date, and the co-crash record barely reacted: lower tail dependence
spiked with the 2022 macro drawdown, only partly reverted, and shows no
Bitcoin-specific channel before or after. The one persistent connection is
directional: a bottom-decile Bitcoin move while the equity market is closed
raises the odds of an NVDA opening-hour tail event by a factor of about eight in
the AI era. A nonparametric Hill calibration restricts the claim to the
conditional risk profile; Bitcoin's deepest tail remains heavier.

## Method

- **Data.** Trades for NVDA, AMD and QQQ come from the NYSE TAQ Millisecond
  database, queried through the WRDS Python API with symbol selection and
  trade-condition filters applied server-side in SQL, then aggregated to hourly
  VWAP bars and back-adjusted for the two NVDA splits. Bitcoin hourly bars come
  from the Binance API.
- **Estimation.** The GAS-t filter and log-likelihood are written from scratch and
  JIT-compiled with numba. Each cell is fit from a grid of starting values, 240
  Nelder-Mead starts spanning the admissible ranges of all five parameters, and
  the best solution is kept; repeated runs reproduce every estimate to four
  decimals. The estimator is checked by simulation recovery and against the
  `arch` package on GARCH(1,1)-t.
- **Inference.** Likelihood-ratio tests on a shared nu, Wald intervals from the
  numerical Hessian with profile-likelihood intervals where the boundary binds,
  sup-F permutation tests for the break dates.
- **Risk model.** Evaluated strictly walk-forward on the final 30% of every era.
  The parametric t quantile over-violates in the six equity cells, a Generalized
  Pareto tail brings three of eight through Kupiec, and rolling filtered
  historical simulation lands the hit rates between 5.0% and 5.4% with all eight
  cells passing (p = 0.27-0.91) and expected shortfall consistent under a
  McNeil-Frey bootstrap.
- **Dependence.** Clayton lower-tail dependence on daily returns, co-exceedance
  logits for the overnight channel, Hill index as a nonparametric check.
- **Tracking.** Every fit and every likelihood-ratio test is logged as an MLflow
  run, so the eight cells can be compared without rereading console output.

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

The headline equivalence holds for the raw trading day with its gaps included,
that is, for the returns a holder actually experiences, and it should not be
quoted without this qualification. The parametric t quantile is not a usable risk
forecaster, so every monetary statement runs through the backtest-validated
filtered simulation, and even that leaves violation clustering unresolved: the
Christoffersen independence test fails in seven of eight cells, so the volatility
dynamics are demonstrably incomplete. The mechanism is identified by elimination
only. No flow data, no positioning data and no investor-level information enters
the thesis, so "migration" is an inference from what the Merge experiment and the
dependence results rule out. Four assets, not a cross-section.
