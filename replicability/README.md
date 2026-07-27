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
    02_parameter_estimation.py         GAS-t(mu) fit + shared-nu LR tests
    03_empirical_summary.ipynb         all tables and figures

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

Two further inputs are provided ready-made and are loaded, not regenerated, by
`03_empirical_summary.ipynb`:

- `daily_prehistory.csv` — daily closing prices for the four assets back to 2005,
  downloaded from Yahoo Finance (in the full project, by `fetch_daily_prehistory.py`).
  Used for the daily-frequency robustness check.
- `rolling_nu_series.csv` — the rolling one-year GAS-t $\nu$ path, produced by the
  rolling estimation in the full project's `tail_class_taxonomy.py`. It is supplied
  precomputed because that estimation is slow; the notebook reads it for the
  structural-break section.
