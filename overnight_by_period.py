"""
overnight_by_period.py — Is the BTC-overnight -> equity-open tail transmission
a 2022 artifact (like the copula dependence) or persistent (like the nu class)?

Same construction as perspective_tests2.py P3b (24/7 BTC, strict windows),
run separately in:
  P1 Crypto      2018-01..2021-12
  P2 preMerge-AI 2022-01..2022-09-14   (short, low power - report anyway)
  P3 postMerge   2022-09-15..2025-12
  P4 postBreak   2023-04..2025-12      (pure AI boom, subset of P3)
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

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

log = open('overnight_by_period_output.txt', 'w', encoding='utf-8')
sys.stdout = Tee(sys.__stdout__, log)

PERIODS = {
    'P1 Crypto':      ('2018-01-01', '2021-12-31'),
    'P2 preMerge-AI': ('2022-01-01', '2022-09-14'),
    'P3 postMerge':   ('2022-09-15', '2025-12-31'),
    'P4 postBreak':   ('2023-04-01', '2025-12-31'),
}

print("Loading data...", flush=True)
raw = pd.read_csv(r'C:\Users\andre\Documents\Bachelor_Thesis\Data\Unified_Market_Data_BTC_2018_2025.csv')
raw['DateTime'] = pd.to_datetime(raw['DateTime'])
raw = raw.sort_values(['Symbol', 'DateTime']).reset_index(drop=True)
raw['Log_Return'] = raw.groupby('Symbol')['VWAP'].transform(lambda x: np.log(x / x.shift(1)))
df = raw.dropna(subset=['Log_Return']).copy()

btc_raw = pd.read_csv(r'C:\Users\andre\Documents\Bachelor_Thesis\Data\BTC_2018_2025_raw.csv')
btc_raw['DateTime'] = pd.to_datetime(btc_raw['DateTime'])
btc_raw = btc_raw.sort_values('DateTime').reset_index(drop=True)
btc_raw['Log_Return'] = np.log(btc_raw['VWAP'] / btc_raw['VWAP'].shift(1))
btc_raw = btc_raw.dropna(subset=['Log_Return']).set_index('DateTime')
print("Loaded.\n", flush=True)

def fisher(cond, outcome):
    a = int((cond & outcome).sum());  b = int((cond & ~outcome).sum())
    c = int((~cond & outcome).sum()); d = int((~cond & ~outcome).sum())
    odds, p = stats.fisher_exact([[a, b], [c, d]], alternative='greater')
    p_cond = a / max(a + b, 1); p_uncond = (a + c) / max(a+b+c+d, 1)
    return odds, p, p_cond, p_uncond, a

print("="*88)
print("BTC overnight crash -> next OPEN-hour tail, by sub-period (strict windows)")
print("="*88)

for target in ['NVDA', 'QQQ']:
    print(f"\n  === Target: {target} ===")
    for pname, (s, e) in PERIODS.items():
        tgt = df[(df['Symbol'] == target) & (df['DateTime'] >= s) & (df['DateTime'] <= e)].copy()
        tgt['Date'] = tgt['DateTime'].dt.date
        days = []
        for date, grp in tgt.groupby('Date'):
            grp = grp.sort_values('DateTime')
            days.append(dict(date=date, open_time=grp['DateTime'].iloc[0],
                             close_time=grp['DateTime'].iloc[-1],
                             day_ret=grp['Log_Return'].sum() * 100,
                             first_bar_ret=grp['Log_Return'].iloc[0] * 100))
        days = pd.DataFrame(days).sort_values('date').reset_index(drop=True)
        overnight = []; nb = []
        for i in range(1, len(days)):
            t0 = days['close_time'].iloc[i-1]; t1 = days['open_time'].iloc[i]
            w = btc_raw.loc[(btc_raw.index > t0) & (btc_raw.index < t1), 'Log_Return']
            overnight.append(w.sum() * 100); nb.append(len(w))
        days = days.iloc[1:].copy()
        days['btc_on'] = overnight; days['nb'] = nb
        days = days[days['nb'] >= 5]

        btc_tail  = days['btc_on'] < days['btc_on'].quantile(0.05)
        open_tail = days['first_bar_ret'] < days['first_bar_ret'].quantile(0.05)
        odds, p, p_cond, p_unc, nj = fisher(btc_tail.values, open_tail.values)
        sig = '***' if p < 0.01 else ('**' if p < 0.05 else ('*' if p < 0.10 else ''))
        print(f"  {pname:16s} (T={len(days):4d}): P(open tail|BTC on-crash)={p_cond:.3f} "
              f"vs base {p_unc:.3f}  OR={odds:6.2f}  p={p:.4f} {sig}  (n_joint={nj})")

print("\nALL DONE. Output: overnight_by_period_output.txt")
log.close()
