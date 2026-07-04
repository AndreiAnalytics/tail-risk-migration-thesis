import requests
import pandas as pd
import numpy as np
import time
import os

DATA_DIR = r'C:\Users\andre\Documents\Bachelor_Thesis\Data'
EQUITY_PATH = os.path.join(DATA_DIR, 'NVDA_AMD_QQQ_2018_2025.csv')
BTC_RAW_PATH = os.path.join(DATA_DIR, 'BTC_2018_2025_raw.csv')
BTC_ALIGNED_PATH = os.path.join(DATA_DIR, 'BTC_2018_2025_aligned.csv')
UNIFIED_PATH = os.path.join(DATA_DIR, 'Unified_Market_Data_2018_2025.csv')


def fetch_binance_hourly(start_date='2018-01-01', end_date='2026-01-01'):
    url = 'https://api.binance.com/api/v3/klines'
    start_ms = int(pd.Timestamp(start_date).timestamp() * 1000)
    end_ms = int(pd.Timestamp(end_date).timestamp() * 1000)

    rows = []
    current = start_ms
    batch = 0

    while current < end_ms:
        resp = requests.get(url, params={
            'symbol': 'BTCUSDT',
            'interval': '1h',
            'startTime': current,
            'limit': 1000
        }, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        if not data:
            break

        rows.extend(data)
        current = data[-1][0] + 3_600_000  # advance one hour
        batch += 1

        if batch % 10 == 0:
            ts = pd.Timestamp(data[-1][0], unit='ms')
            print(f'  fetched through {ts.date()} ({len(rows):,} bars)')

        time.sleep(0.08)

    cols = ['open_time', 'Open', 'High', 'Low', 'Close', 'Volume',
            'close_time', 'QuoteVolume', 'n_trades',
            'taker_buy_base', 'taker_buy_quote', '_']
    df = pd.DataFrame(rows, columns=cols)

    for c in ['Open', 'High', 'Low', 'Close', 'Volume', 'QuoteVolume']:
        df[c] = df[c].astype(float)

    # UTC open_time → US/Eastern (handles DST)
    df['DateTime'] = (
        pd.to_datetime(df['open_time'], unit='ms', utc=True)
        .dt.tz_convert('US/Eastern')
        .dt.tz_localize(None)
    )

    df['VWAP'] = df['QuoteVolume'] / df['Volume']
    df['Symbol'] = 'BTC'

    return df[['Symbol', 'DateTime', 'Open', 'High', 'Low', 'Close', 'Volume', 'VWAP']]


def main():
    # ── 1. Load equity timestamps ──────────────────────────────────────────────
    print('Loading equity data...')
    equity = pd.read_csv(EQUITY_PATH)
    equity['DateTime'] = pd.to_datetime(equity['DateTime'])
    equity_ts = set(equity['DateTime'])
    print(f'  {len(equity):,} equity rows | {len(equity_ts):,} unique timestamps')

    # ── 2. Fetch BTC ───────────────────────────────────────────────────────────
    print('\nFetching BTCUSDT hourly from Binance (2018-01-01 → 2026-01-01)...')
    btc_raw = fetch_binance_hourly()
    print(f'  Raw BTC bars: {len(btc_raw):,}')
    btc_raw.to_csv(BTC_RAW_PATH, index=False)
    print(f'  Saved raw → {BTC_RAW_PATH}')

    # ── 3. Align: keep only hours that appear in equity data ───────────────────
    btc_aligned = btc_raw[btc_raw['DateTime'].isin(equity_ts)].copy()
    btc_aligned = btc_aligned.sort_values('DateTime').reset_index(drop=True)
    print(f'  Aligned BTC bars (equity-hour filter): {len(btc_aligned):,}')
    btc_aligned.to_csv(BTC_ALIGNED_PATH, index=False)
    print(f'  Saved aligned → {BTC_ALIGNED_PATH}')

    # ── 4. Build unified dataset ───────────────────────────────────────────────
    unified = pd.concat([equity, btc_aligned], ignore_index=True)
    unified = unified.sort_values(['DateTime', 'Symbol']).reset_index(drop=True)
    unified.to_csv(UNIFIED_PATH, index=False)
    print(f'\nUnified dataset saved → {UNIFIED_PATH}')
    print(f'Total rows: {len(unified):,}')

    # ── 5. Coverage summary ────────────────────────────────────────────────────
    print('\n── Coverage ─────────────────────────────────────────────────────────')
    summary = (
        unified.groupby('Symbol')['DateTime']
        .agg(Start='min', End='max', Bars='count')
    )
    print(summary.to_string())


if __name__ == '__main__':
    main()
