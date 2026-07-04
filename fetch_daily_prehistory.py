"""
fetch_daily_prehistory.py — Daily closes for the pre-crypto tail-class test.
Saves to Data/daily_prehistory.csv (new file; touches nothing existing).
"""
import yfinance as yf
import pandas as pd

frames = []
for tkr, name in [('NVDA', 'NVDA'), ('AMD', 'AMD'), ('QQQ', 'QQQ'), ('BTC-USD', 'BTC')]:
    print(f'Fetching {tkr}...', flush=True)
    d = yf.download(tkr, start='2005-01-01', end='2026-01-01',
                    auto_adjust=True, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d[['Close']].rename(columns={'Close': 'Close'})
    d['Symbol'] = name
    d = d.reset_index()
    print(f'  {name}: {len(d)} rows, {d["Date"].min().date()} -> {d["Date"].max().date()}', flush=True)
    frames.append(d)

out = pd.concat(frames, ignore_index=True)
out.to_csv(r'C:\Users\andre\Documents\Bachelor_Thesis\Data\daily_prehistory.csv', index=False)
print(f'Saved Data/daily_prehistory.csv ({len(out)} rows)')
