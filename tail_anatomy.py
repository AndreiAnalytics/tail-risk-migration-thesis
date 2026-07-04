"""
tail_anatomy.py — Where do the tail events live, and are they real?

For each asset/era: take the 5% worst hourly returns on the full grid and
tabulate (a) their distribution across bar stamps (hour of day), and (b) the
volume of those bars relative to the asset's median bar volume. High-volume
tail bars = genuine repricing; tiny-volume tail bars = illiquidity artefact.
"""
import sys
import numpy as np
import pandas as pd

class Tee:
    def __init__(self, *files): self.files = files
    def write(self, obj):
        for f in self.files:
            try: f.write(obj); f.flush()
            except Exception: pass
    def flush(self):
        for f in self.files:
            try: f.flush()
            except Exception: pass

log = open('tail_anatomy_output.txt', 'w', encoding='utf-8')
sys.stdout = Tee(sys.__stdout__, log)

ERA_DATES = {'Crypto': ('2018-01-01', '2021-12-31'), 'AI': ('2022-01-01', '2025-12-31')}

raw = pd.read_csv(r'C:\Users\andre\Documents\Bachelor_Thesis\Data\Unified_Market_Data_BTC_2018_2025.csv')
raw['DateTime'] = pd.to_datetime(raw['DateTime'])
raw = raw.sort_values(['Symbol', 'DateTime']).reset_index(drop=True)
raw['LR'] = raw.groupby('Symbol')['VWAP'].transform(lambda x: np.log(x / x.shift(1)))
df = raw.dropna(subset=['LR']).copy()
df['hour'] = df['DateTime'].dt.hour

# Bucket definitions (bar stamped h covers (h-1, h) under start-of-hour grid;
# treat conservatively by stamp): 4 = overnight-gap return; 5-9 premarket;
# 10-16 regular session incl. open(10) and close(16); 17-19 after-hours.
def bucket(h):
    if h == 4: return 'overnight gap (04)'
    if 5 <= h <= 9: return 'premarket (05-09)'
    if h == 10: return 'open hour (10)'
    if 11 <= h <= 15: return 'mid-session (11-15)'
    if h == 16: return 'close hour (16)'
    return 'after-hours (17-19)'
df['bucket'] = df['hour'].map(bucket)

BUCKETS = ['overnight gap (04)', 'premarket (05-09)', 'open hour (10)',
           'mid-session (11-15)', 'close hour (16)', 'after-hours (17-19)']

for sym in ['NVDA', 'QQQ', 'BTC']:
    for era in ['Crypto', 'AI']:
        s, e = ERA_DATES[era]
        sub = df[(df['Symbol'] == sym) & (df['DateTime'] >= s) & (df['DateTime'] <= e)].copy()
        q = sub['LR'].quantile(0.05)
        tail = sub[sub['LR'] < q]
        med_vol = sub['Volume'].median()

        print(f"\n=== {sym} {era}  (T={len(sub)}, tail events={len(tail)}, "
              f"median bar volume={med_vol:,.0f}) ===")
        print(f"  {'bucket':22s}  {'% of all bars':>13}  {'% of tail events':>16}  "
              f"{'conc.':>6}  {'tail-bar vol / median':>21}")
        for b in BUCKETS:
            share_all = (sub['bucket'] == b).mean() * 100
            share_tail = (tail['bucket'] == b).mean() * 100
            conc = share_tail / share_all if share_all > 0 else np.nan
            vol_ratio = tail.loc[tail['bucket'] == b, 'Volume'].median() / med_vol \
                        if (tail['bucket'] == b).any() else np.nan
            print(f"  {b:22s}  {share_all:12.1f}%  {share_tail:15.1f}%  "
                  f"{conc:6.2f}  {vol_ratio:21.2f}")

print("""
READING:
  'conc.' > 1: tail events over-represented in that bucket.
  'tail-bar vol / median' >> 1: tail events happen on HEAVY volume (real
  repricing). << 1: tail events happen on thin volume (illiquidity artefact).
""")
log.close()
