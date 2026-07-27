"""Generate Data/daily_prehistory.csv: split-adjusted daily closing prices for
the four assets back to 2005, from Yahoo Finance. Feeds the daily-frequency
robustness test in 03_empirical_summary.ipynb. Requires the yfinance package
and a network connection; the output ships precomputed so it need not be run."""

import os
import pandas as pd
import yfinance as yf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(BASE_DIR, 'Data', 'daily_prehistory.csv')

TICKERS = [('NVDA', 'NVDA'), ('AMD', 'AMD'), ('QQQ', 'QQQ'), ('BTC-USD', 'BTC')]


def main():
    frames = []
    for ticker, name in TICKERS:
        d = yf.download(ticker, start='2005-01-01', end='2026-01-01',
                        auto_adjust=True, progress=False)
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d = d[['Close']].copy()
        d['Symbol'] = name
        d = d.reset_index()
        print(f'{name}: {len(d)} rows, {d["Date"].min().date()} to {d["Date"].max().date()}')
        frames.append(d)

    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT_PATH, index=False)
    print('Saved', OUT_PATH)


if __name__ == '__main__':
    main()
