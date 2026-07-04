"""
build_unified_btc.py

Builds Unified_Market_Data_BTC_2018_2025.csv from scratch:
  1. Loads raw equity data (NVDA_AMD_QQQ_2018_2025.csv)
  2. Applies both NVDA stock-split back-adjustments
  3. Fixes the QQQ outlier bar (2025-06-16 16:00)
  4. Fetches BTCUSDT hourly OHLCV from Binance public API
  5. Aligns BTC to the equity hourly grid
  6. Combines and saves — does NOT touch any existing file
"""

import requests
import pandas as pd
import numpy as np
import time
import os

DATA_DIR = r'C:\Users\andre\Documents\Bachelor_Thesis\Data'
EQUITY_RAW  = os.path.join(DATA_DIR, 'NVDA_AMD_QQQ_2018_2025.csv')
BTC_CACHE   = os.path.join(DATA_DIR, 'BTC_2018_2025_raw.csv')
OUTPUT_PATH = os.path.join(DATA_DIR, 'Unified_Market_Data_BTC_2018_2025.csv')


# ── 1. Load and adjust equity data ────────────────────────────────────────────

def load_and_adjust_equity(path):
    print('Loading raw equity data...')
    df = pd.read_csv(path)
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    price_cols = ['Open', 'High', 'Low', 'Close', 'VWAP']

    # NVDA: 10-for-1 split effective 2024-06-10
    # All NVDA bars whose timestamp is before market open on that date are raw
    split_2024 = pd.Timestamp('2024-06-10')
    mask_10 = (df['Symbol'] == 'NVDA') & (df['DateTime'] < split_2024)
    df.loc[mask_10, price_cols] = df.loc[mask_10, price_cols] / 10
    df.loc[mask_10, 'Volume']   = df.loc[mask_10, 'Volume']   * 10
    print(f'  10-for-1 adjustment: {mask_10.sum():,} NVDA rows')

    # NVDA: 4-for-1 split effective 2021-07-20
    # Apply on top of the 10-for-1 already applied above
    split_2021 = pd.Timestamp('2021-07-20')
    mask_4 = (df['Symbol'] == 'NVDA') & (df['DateTime'] < split_2021)
    df.loc[mask_4, price_cols] = df.loc[mask_4, price_cols] / 4
    df.loc[mask_4, 'Volume']   = df.loc[mask_4, 'Volume']   * 4
    print(f'  4-for-1 adjustment : {mask_4.sum():,} NVDA rows')
    print(f'  Cumulative divisor for pre-2021 data: 40x price, 40x volume')

    # QQQ outlier: 2025-06-16 16:00 — set Close and VWAP to NaN, interpolate
    outlier_ts  = pd.Timestamp('2025-06-16 16:00:00')
    outlier_mask = (df['Symbol'] == 'QQQ') & (df['DateTime'] == outlier_ts)
    if outlier_mask.any():
        df.loc[outlier_mask, ['Close', 'VWAP']] = np.nan
        df['Close'] = df.groupby('Symbol')['Close'].transform(
            lambda x: x.interpolate(method='linear'))
        df['VWAP']  = df.groupby('Symbol')['VWAP'].transform(
            lambda x: x.interpolate(method='linear'))
        print(f'  QQQ outlier at {outlier_ts} interpolated')
    else:
        print(f'  QQQ outlier timestamp not found — skipping')

    return df


# ── 2. Fetch BTC from Binance ─────────────────────────────────────────────────

def fetch_btc_binance(start='2018-01-01', end='2026-01-01'):
    """Download BTCUSDT hourly klines from Binance public API."""
    if os.path.exists(BTC_CACHE):
        print(f'Loading cached BTC data from {BTC_CACHE}...')
        df = pd.read_csv(BTC_CACHE)
        df['DateTime'] = pd.to_datetime(df['DateTime'])
        return df

    print('Fetching BTCUSDT hourly from Binance...')
    url      = 'https://api.binance.com/api/v3/klines'
    start_ms = int(pd.Timestamp(start).timestamp() * 1000)
    end_ms   = int(pd.Timestamp(end).timestamp()   * 1000)

    rows, current, batch = [], start_ms, 0
    while current < end_ms:
        resp = requests.get(url, params={
            'symbol': 'BTCUSDT', 'interval': '1h',
            'startTime': current, 'limit': 1000
        }, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if not data:
            break
        rows.extend(data)
        current = data[-1][0] + 3_600_000
        batch  += 1
        if batch % 20 == 0:
            print(f'  ...fetched through {pd.Timestamp(data[-1][0], unit="ms").date()}')
        time.sleep(0.08)

    cols = ['open_time', 'Open', 'High', 'Low', 'Close', 'Volume',
            'close_time', 'QuoteVolume', 'n_trades',
            'taker_buy_base', 'taker_buy_quote', '_']
    raw = pd.DataFrame(rows, columns=cols)

    for c in ['Open', 'High', 'Low', 'Close', 'Volume', 'QuoteVolume']:
        raw[c] = raw[c].astype(float)

    # UTC open_time → US/Eastern naive (matches equity DateTime column)
    raw['DateTime'] = (
        pd.to_datetime(raw['open_time'], unit='ms', utc=True)
        .dt.tz_convert('US/Eastern')
        .dt.tz_localize(None)
    )

    # VWAP = quote asset volume / base asset volume
    raw['VWAP']   = raw['QuoteVolume'] / raw['Volume']
    raw['Symbol'] = 'BTC'

    df = raw[['Symbol', 'DateTime', 'Open', 'High', 'Low', 'Close', 'Volume', 'VWAP']].copy()
    df.to_csv(BTC_CACHE, index=False)
    print(f'  Raw BTC bars: {len(df):,} - cached to {BTC_CACHE}')
    return df


# ── 3. Align BTC to equity hourly grid ───────────────────────────────────────

def align_btc(btc_df, equity_df):
    """Keep only BTC hours that appear in the equity dataset."""
    equity_ts  = set(equity_df['DateTime'])
    btc_aligned = btc_df[btc_df['DateTime'].isin(equity_ts)].copy()
    btc_aligned = btc_aligned.sort_values('DateTime').reset_index(drop=True)
    print(f'  BTC aligned bars (equity-hour filter): {len(btc_aligned):,}')
    return btc_aligned


# ── 4. Main ───────────────────────────────────────────────────────────────────

def main():
    equity  = load_and_adjust_equity(EQUITY_RAW)
    btc_raw = fetch_btc_binance()
    btc     = align_btc(btc_raw, equity)

    unified = pd.concat([equity, btc], ignore_index=True)
    unified = unified.sort_values(['DateTime', 'Symbol']).reset_index(drop=True)
    unified.to_csv(OUTPUT_PATH, index=False)

    print(f'\nSaved: {OUTPUT_PATH}')
    print(f'Total rows: {len(unified):,}\n')

    summary = unified.groupby('Symbol')['DateTime'].agg(
        Start='min', End='max', Bars='count'
    )
    print(summary.to_string())

    # Sanity check: NVDA prices around both splits
    nvda = unified[unified['Symbol'] == 'NVDA'].copy()
    print('\n── NVDA sanity check (split boundary) ──────────────────────────────')
    for dt in ['2021-07-19 19:00', '2021-07-20 04:00',
               '2024-06-09 19:00', '2024-06-10 04:00']:
        row = nvda[nvda['DateTime'] == dt][['DateTime', 'Close']].values
        if len(row):
            print(f'  {row[0][0]}  Close = ${row[0][1]:.4f}')


if __name__ == '__main__':
    main()
