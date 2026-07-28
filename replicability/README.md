# Replication package

Self-contained code and data for the thesis *Tail-Risk Migration from Bitcoin
to AI Equities*. Run the two analysis files from the aggregated data in `Data/`;
no WRDS access is needed.

## Contents

    Data/                              aggregated inputs (no raw trades)
      Unified_Market_Data_BTC_2018_2025.csv   hourly OHLCV+VWAP, all four assets
      BTC_2018_2025_raw.csv                   24/7 Bitcoin bars (overnight section)
      daily_prehistory.csv                    daily closes back to 2005 (Yahoo Finance)
      rolling_nu_series.csv                   precomputed rolling one-year nu path
    01_data_aggregation.ipynb          how the unified file is built (needs WRDS)
    02_parameter_estimation.py         GAS-t(mu) fit (free- and zero-mean) + LR tests
    03_empirical_summary.ipynb         all Chapter 4 tables and figures
    build_rolling_nu.py                regenerates Data/rolling_nu_series.csv
    fetch_daily_prehistory.py          regenerates Data/daily_prehistory.csv (Yahoo)
    figures_descriptive.py             the three Chapter 3 figures

## Run order

Tested with Python 3.9.12 and the pinned versions in `requirements.txt`.

    pip install -r requirements.txt

1. `02_parameter_estimation.py` — `python 02_parameter_estimation.py`. Fits the
   eight asset-era cells from a 240-start grid and writes `gas_parameters.csv`.
   About 10-15 minutes.
2. `03_empirical_summary.ipynb` — run top to bottom. Reproduces every table and
   figure. A few hours end to end; the slow parts are the equivalence profiling
   and the deseasonalised refits.

The notebook is stored with the outputs of a full run, and `gas_parameters.csv`
and `figures/` hold that run's results, so everything can be read without
executing anything.

Run 02 first: `03_empirical_summary.ipynb` reads the eight GAS-t degrees-of-freedom
estimates from `gas_parameters.csv` as warm-start seeds for its live re-fits. If
the file is absent it falls back to built-in seeds, so 03 still runs on its own.

## Note on the data

The equity series come from NYSE TAQ millisecond trades, aggregated to hourly
bars and back-adjusted for the two NVDA splits. The raw trade file is licensed
and not redistributable, so `Data/` holds the aggregated, adjusted output rather
than the raw trades. `01_data_aggregation.ipynb` documents the extraction for
anyone with a WRDS subscription; the Bitcoin steps use the public Binance API.

Two further inputs in `Data/` are supplied precomputed and loaded by
`03_empirical_summary.ipynb`; each has a generating script here:

- `daily_prehistory.csv` — daily closing prices for the four assets back to 2005
  from Yahoo Finance, used for the daily-frequency robustness check. Regenerate
  with `python fetch_daily_prehistory.py` (needs `yfinance` and a network).
- `rolling_nu_series.csv` — the rolling one-year GAS-t $\nu$ path behind the
  allegiance figure and the sup-F break dates. Regenerate with
  `python build_rolling_nu.py` (a few hundred window fits; slower than the rest).

## Reproducing the figures and Table 4.1

The Chapter 4 figures are produced by `03_empirical_summary.ipynb` (into
`figures/`). The three Chapter 3 figures — the NVDA split-adjustment before/after
pair, the by-era return-correlation matrices, and the annotated price-events
chart — come from `python figures_descriptive.py`.

`02_parameter_estimation.py` reports both the free-mean GAS-t($\mu$) estimates
(used for all inference) and the zero-mean (μ = 0) estimates printed as Table 4.1,
in the `nu_mu0` column of `gas_parameters.csv`. The zero-mean fit reproduces
Table 4.1 in seven of the eight cells.

AMD in the crypto era is the exception, and the script shows why. Its μ = 0
likelihood surface has two optima: a near-unit-persistence one
($\beta = 0.988$, $\nu = 2.190$) — the value printed in Table 4.1 — and a
low-persistence one ($\beta = 0.702$, $\nu = 2.096$) that fits better
(negative log-likelihood 13420 vs 13531). The last block of `02` reproduces
both: seeding the optimiser at high persistence recovers the table value
exactly, seeding it low finds the global optimum. The grid search therefore
selects $\nu = 2.096$, and all downstream inference uses the free-mean $\nu$,
consistent with Section 4.1 of the thesis.
