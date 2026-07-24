"""
merge_event_test.py — THE CHANNEL-SWITCH TEST.

NVDA had a documented cash-flow link to crypto (GPU mining demand; SEC
disclosure fine, May 2022). The Ethereum Merge (2022-09-15) ended GPU mining:
the fundamental crypto->NVDA channel went to zero on a known date.

Hypothesis grid (mining channel alive/dead vs tail integration):
  Period 1  Crypto era      2018-01..2021-12   mining ALIVE
  Period 2  pre-Merge AI    2022-01..2022-09-14 mining ALIVE (crypto winter)
  Period 3  post-Merge      2022-09-15..2025-12 mining DEAD

If the BTC-specific tail channel to NVDA is ABSENT while mining was alive
(P1, P2) and PRESENT after mining died (P3), fundamentals cannot explain the
integration -> shared speculative investor base is the remaining channel.

Tests:
  M1. Co-exceedance conditional probabilities + Fisher, per period,
      BTC-only days (no QQQ tail) -> NVDA tail.
  M2. Logit NVDA_tail ~ BTC_tail + QQQ_tail per period; plus pooled logit
      with BTC x postMerge interaction (DiD-style) within the AI era.
  M3. Clayton lambda_L per period (BTC-NVDA vs BTC-QQQ placebo).
  M4. Rolling 1-year lambda_L path (monthly step), events marked:
      Merge 2022-09-15, ChatGPT 2022-11-30, NVDA nu-break 2023-04.
      -> WHEN did dependence ramp? Before Merge (crypto-winter comovement)
      or after (AI-era phenomenon)?
"""
import sys, os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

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

log = open('merge_event_output.txt', 'w', encoding='utf-8')
sys.stdout = Tee(sys.__stdout__, log)

MERGE   = pd.Timestamp('2022-09-15')
CHATGPT = pd.Timestamp('2022-11-30')
NVDA_BREAK = pd.Timestamp('2023-04-01')

PERIODS = {
    'P1 Crypto (mining alive)':   ('2018-01-01', '2021-12-31'),
    'P2 preMerge-AI (alive)':     ('2022-01-01', '2022-09-14'),
    'P3 postMerge (mining dead)': ('2022-09-15', '2025-12-31'),
}

print("Loading data...", flush=True)
raw = pd.read_csv(r'C:\Users\andre\Documents\Bachelor_Thesis\Data\Unified_Market_Data_BTC_2018_2025.csv')
raw['DateTime'] = pd.to_datetime(raw['DateTime'])
raw = raw.sort_values(['Symbol', 'DateTime']).reset_index(drop=True)
raw['Log_Return'] = raw.groupby('Symbol')['VWAP'].transform(lambda x: np.log(x / x.shift(1)))
df = raw.dropna(subset=['Log_Return']).copy()
print(f"Loaded {len(df):,} rows.\n", flush=True)

def get_daily_range(sym, start, end):
    mask = (df['Symbol'] == sym) & (df['DateTime'] >= start) & (df['DateTime'] <= end)
    sub = df.loc[mask, ['DateTime', 'Log_Return']].copy()
    sub['Date'] = sub['DateTime'].dt.date
    return sub.groupby('Date')['Log_Return'].sum() * 100

def joined_daily(start, end, syms=('BTC', 'NVDA', 'AMD', 'QQQ')):
    out = None
    for s in syms:
        d = get_daily_range(s, start, end).to_frame(s)
        out = d if out is None else out.join(d, how='inner')
    return out.dropna()

def clayton_nll(theta, u, v):
    if theta <= 0: return 1e10
    log_c = (np.log(1 + theta) - (1 + theta) * (np.log(u) + np.log(v))
             - (2 + 1/theta) * np.log(u**(-theta) + v**(-theta) - 1))
    if np.any(~np.isfinite(log_c)): return 1e10
    return -float(np.sum(log_c))

def fit_clayton(u, v):
    best_nll = np.inf; best_theta = 1.0
    for t0 in [0.1, 0.5, 1.0, 2.0, 5.0]:
        try:
            res = minimize(clayton_nll, [t0], args=(u, v), method='Nelder-Mead',
                           options={'maxiter': 5000, 'xatol': 1e-7})
            if res.fun < best_nll and res.x[0] > 0:
                best_nll = res.fun; best_theta = float(res.x[0])
        except Exception: pass
    return best_theta, 2**(-1/best_theta)

def pseudo_u(x):
    return stats.rankdata(x) / (len(x) + 1)

# ═══════════════════════════════════════════════════════════════════════════
# M1 + M2 — CO-EXCEEDANCE BY PERIOD
# ═══════════════════════════════════════════════════════════════════════════
print("="*84)
print("M1/M2 — BTC-specific tail channel to NVDA by mining-channel regime")
print("  Tail = bottom 5% of daily returns WITHIN each period.")
print("="*84)

import statsmodels.api as sm

period_data = {}
for pname, (s, e) in PERIODS.items():
    j = joined_daily(s, e)
    tails = {c: (j[c] < j[c].quantile(0.05)).astype(int).values for c in j.columns}
    period_data[pname] = (j, tails)
    tb, tn, tq = tails['BTC'], tails['NVDA'], tails['QQQ']
    T = len(j)

    btc_only = (tb == 1) & (tq == 0)
    p_cond = tn[btc_only].mean() if btc_only.sum() > 0 else np.nan
    base = tn.mean()

    a = int((btc_only & (tn == 1)).sum()); b = int((btc_only & (tn == 0)).sum())
    c = int((~btc_only & (tn == 1)).sum()); d = int((~btc_only & (tn == 0)).sum())
    odds, fp = stats.fisher_exact([[a, b], [c, d]], alternative='greater')

    print(f"\n  --- {pname}  (T={T} days, {int(tn.sum())} NVDA tail events) ---")
    print(f"  P(NVDA tail | BTC-only crash day) = {p_cond:.4f}  vs base {base:.4f}"
          f"   n_btc_only={int(btc_only.sum())}  n_joint={a}")
    print(f"  Fisher (one-sided): OR={odds:.2f}  p={fp:.4f}")

    try:
        X = sm.add_constant(np.column_stack([tb, tq]))
        m = sm.Logit(tn, X).fit(disp=0)
        print(f"  Logit: beta_BTC={m.params[1]:+.3f} (OR={np.exp(m.params[1]):6.2f}, p={m.pvalues[1]:.4f})"
              f"  beta_QQQ={m.params[2]:+.3f} (p={m.pvalues[2]:.4f})")
    except Exception as ex:
        print(f"  Logit unstable in this window ({ex.__class__.__name__}) — Fisher above is primary")

# DiD-style: pooled AI era, interaction BTC x postMerge
print("\n  --- Pooled AI era (2022-2025), DiD-style interaction ---")
j_ai = joined_daily('2022-01-01', '2025-12-31')
post = (pd.to_datetime(j_ai.index) >= MERGE).astype(int)
tails_ai = {c: (j_ai[c] < j_ai[c].quantile(0.05)).astype(int).values for c in j_ai.columns}
tb, tn, tq = tails_ai['BTC'], tails_ai['NVDA'], tails_ai['QQQ']
try:
    X = sm.add_constant(np.column_stack([tb, tq, post, tb*post, tq*post]))
    m = sm.Logit(tn, X).fit(disp=0)
    names = ['const', 'BTC', 'QQQ', 'post', 'BTCxPost', 'QQQxPost']
    for i, nm in enumerate(names):
        print(f"    {nm:9s}  beta={m.params[i]:+8.3f}  p={m.pvalues[i]:.4f}")
    print(f"    -> BTCxPost is the channel-emergence estimate "
          f"(OR multiplier {np.exp(m.params[4]):.2f}, p={m.pvalues[4]:.4f})")
except Exception as ex:
    print(f"    [pooled logit failed: {ex}]")

# ═══════════════════════════════════════════════════════════════════════════
# M3 — CLAYTON lambda_L BY PERIOD
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*84)
print("M3 — Clayton lower tail dependence by mining regime")
print("="*84)
print(f"\n  {'Pair':10s}  {'Period':28s}  {'T':>5}  {'theta':>8}  {'lambda_L':>9}  {'emp_lam':>8}")
print("  " + "-"*78)
for pair_b in ['NVDA', 'QQQ']:
    for pname, (s, e) in PERIODS.items():
        j = joined_daily(s, e, syms=('BTC', pair_b))
        u = pseudo_u(j['BTC'].values); v = pseudo_u(j[pair_b].values)
        theta, lam = fit_clayton(u, v)
        emp = np.mean((u < 0.05) & (v < 0.05)) / 0.05
        print(f"  BTC-{pair_b:5s}  {pname:28s}  {len(j):5d}  {theta:8.4f}  {lam:9.4f}  {emp:8.4f}",
              flush=True)
    print()

# ═══════════════════════════════════════════════════════════════════════════
# M4 — ROLLING 1-YEAR lambda_L PATH
# ═══════════════════════════════════════════════════════════════════════════
print("="*84)
print("M4 — Rolling 1-year Clayton lambda_L (monthly step): WHEN did dependence ramp?")
print("="*84)

j_all = joined_daily('2018-01-01', '2025-12-31')
j_all.index = pd.to_datetime(j_all.index)

paths = {}
for pair_b in ['NVDA', 'AMD', 'QQQ']:
    pts = []
    win_start = j_all.index.min()
    while True:
        win_end = win_start + pd.Timedelta(days=365)
        if win_end > j_all.index.max(): break
        w = j_all.loc[(j_all.index >= win_start) & (j_all.index < win_end)]
        if len(w) >= 150:
            u = pseudo_u(w['BTC'].values); v = pseudo_u(w[pair_b].values)
            theta, lam = fit_clayton(u, v)
            pts.append((win_start + pd.Timedelta(days=182), lam))
        win_start += pd.Timedelta(days=30)
    paths[pair_b] = pts
    print(f"  BTC-{pair_b}: {len(pts)} windows", flush=True)

COLORS = {'NVDA': '#76B900', 'AMD': '#ED1C24', 'QQQ': '#0066CC'}
fig, ax = plt.subplots(figsize=(12, 5.5))
for pair_b, pts in paths.items():
    d, l = zip(*pts)
    ax.plot(d, l, label=f'BTC-{pair_b}', color=COLORS[pair_b], lw=1.9)
ax.axvline(MERGE, color='black', ls='--', lw=1.4, label='ETH Merge (GPU mining ends)')
ax.axvline(CHATGPT, color='purple', ls=':', lw=1.4, label='ChatGPT launch')
ax.axvline(NVDA_BREAK, color='red', ls='-.', lw=1.2, label='NVDA tail break (2023-04)')
ax.set_ylabel('Clayton lambda_L (co-crash probability)')
ax.set_xlabel('Window midpoint')
ax.set_title('Rolling 1-year lower tail dependence with Bitcoin\n'
             'The mining channel dies at the Merge — does dependence fall (fundamental) or rise (speculative)?')
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig('figures/rolling_lambdaL_merge.png', dpi=150); plt.close()
print("  Saved figures/rolling_lambdaL_merge.png", flush=True)

# Quantify the ramp timing: mean lambda_L in phases for BTC-NVDA
print(f"\n  BTC-NVDA rolling lambda_L phase means (by window midpoint):")
pts = paths['NVDA']
phases = [('2018-2021 (mining alive)', None, pd.Timestamp('2022-01-01')),
          ('2022-01..Merge',  pd.Timestamp('2022-01-01'), MERGE),
          ('Merge..ChatGPT',  MERGE, CHATGPT),
          ('ChatGPT..NVDA break', CHATGPT, NVDA_BREAK),
          ('post NVDA break', NVDA_BREAK, None)]
for name, a, b in phases:
    vals = [l for d, l in pts if (a is None or d >= a) and (b is None or d < b)]
    if vals:
        print(f"    {name:24s}  mean={np.mean(vals):.4f}  n={len(vals)}")

print("\nALL DONE. Output: merge_event_output.txt | Figure: figures/rolling_lambdaL_merge.png")
log.close()
