"""
make_ch4_figures.py — Three figures for the under-graphed second half of Ch.4.

  F1 es_bridge.png        — tail-hour cost per EUR 1m, by asset and era
                            (computed from raw data, model-free)
  F2 overnight_OR.png     — BTC-overnight -> open-hour tail odds ratios by
                            period, forward vs reverse (recomputed from data)
  F3 hill_calibration.png — observed Hill index vs simulated t(nu) band per
                            cell (values from hill_calibration.py, reproduced
                            there; hardcoded here with provenance)
"""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'serif'
COLORS = {'BTC': '#F7931A', 'NVDA': '#76B900', 'AMD': '#ED1C24', 'QQQ': '#0066CC'}
ASSETS = ['BTC', 'NVDA', 'AMD', 'QQQ']
ERA_DATES = {'Crypto': ('2018-01-01', '2021-12-31'), 'AI': ('2022-01-01', '2025-12-31')}

print("Loading data...", flush=True)
raw = pd.read_csv(r'C:\Users\andre\Documents\Bachelor_Thesis\Data\Unified_Market_Data_BTC_2018_2025.csv')
raw['DateTime'] = pd.to_datetime(raw['DateTime'])
raw = raw.sort_values(['Symbol', 'DateTime']).reset_index(drop=True)
raw['Log_Return'] = raw.groupby('Symbol')['VWAP'].transform(lambda x: np.log(x / x.shift(1)))
df = raw.dropna(subset=['Log_Return']).copy()

def get_y(sym, era):
    s, e = ERA_DATES[era]
    m = (df['Symbol'] == sym) & (df['DateTime'] >= s) & (df['DateTime'] <= e)
    return df.loc[m, 'Log_Return'].values * 100

# ════════════════════════════ F1 — ES BRIDGE ════════════════════════════════
es = {}
for sym in ASSETS:
    for era in ['Crypto', 'AI']:
        y = get_y(sym, era)
        q = np.quantile(y, 0.05)
        es[(sym, era)] = abs(np.mean(y[y < q])) / 100 * 1_000_000   # EUR per 1m

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(ASSETS)); w = 0.36
cr = [es[(s, 'Crypto')] for s in ASSETS]
ai = [es[(s, 'AI')] for s in ASSETS]
b1 = ax.bar(x - w/2, cr, w, label='Crypto era (2018–21)',
            color=[COLORS[s] for s in ASSETS], alpha=0.45, edgecolor='gray')
b2 = ax.bar(x + w/2, ai, w, label='AI era (2022–25)',
            color=[COLORS[s] for s in ASSETS], alpha=0.95, edgecolor='black')
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width()/2, r.get_height() + 300,
                f'{r.get_height():,.0f}', ha='center', fontsize=8.5)
ax.axhline(es[('BTC', 'AI')], color='dimgray', lw=1.0, ls='--', alpha=0.7)
ax.text(3.42, es[('BTC', 'AI')] + 350, 'BTC = NVDA (AI era)', fontsize=8.5,
        color='dimgray', ha='right')
ax.set_xticks(x); ax.set_xticklabels(ASSETS)
ax.set_ylabel('Average loss in a 5%-tail hour, EUR per 1m position')
ax.set_title('The bridge: what a bad hour costs — model-free tail-hour loss by era')
ax.legend(); plt.tight_layout()
plt.savefig('figures/es_bridge.png', dpi=150); plt.close()
print("Saved figures/es_bridge.png", flush=True)

# ════════════════════════ F2 — OVERNIGHT ODDS RATIOS ════════════════════════
btc_raw = pd.read_csv(r'C:\Users\andre\Documents\Bachelor_Thesis\Data\BTC_2018_2025_raw.csv')
btc_raw['DateTime'] = pd.to_datetime(btc_raw['DateTime'])
btc_raw = btc_raw.sort_values('DateTime').reset_index(drop=True)
btc_raw['Log_Return'] = np.log(btc_raw['VWAP'] / btc_raw['VWAP'].shift(1))
btc_raw = btc_raw.dropna(subset=['Log_Return']).set_index('DateTime')

PERIODS = {'Crypto era\n2018–21': ('2018-01-01', '2021-12-31'),
           'Pre-Merge\n2022': ('2022-01-01', '2022-09-14'),
           'Post-Merge\n2022–25': ('2022-09-15', '2025-12-31'),
           'AI boom\n2023-04+': ('2023-04-01', '2025-12-31')}

def overnight_or(target, s, e):
    tgt = df[(df['Symbol'] == target) & (df['DateTime'] >= s) & (df['DateTime'] <= e)].copy()
    tgt['Date'] = tgt['DateTime'].dt.date
    rows = []
    for date, grp in tgt.groupby('Date'):
        grp = grp.sort_values('DateTime')
        rows.append((grp['DateTime'].iloc[0], grp['DateTime'].iloc[-1],
                     grp['Log_Return'].iloc[0] * 100))
    rows = pd.DataFrame(rows, columns=['open_t', 'close_t', 'first_ret'])
    on = []
    for i in range(1, len(rows)):
        t0, t1 = rows['close_t'].iloc[i-1], rows['open_t'].iloc[i]
        w = btc_raw.loc[(btc_raw.index > t0) & (btc_raw.index < t1), 'Log_Return']
        on.append(w.sum() * 100 if len(w) >= 5 else np.nan)
    rows = rows.iloc[1:].copy(); rows['btc_on'] = on
    rows = rows.dropna(subset=['btc_on'])
    bt = (rows['btc_on'] < rows['btc_on'].quantile(0.05)).values
    ot = (rows['first_ret'] < rows['first_ret'].quantile(0.05)).values
    a = int((bt & ot).sum()); b = int((bt & ~ot).sum())
    c = int((~bt & ot).sum()); d = int((~bt & ~ot).sum())
    odds, p = stats.fisher_exact([[a, b], [c, d]], alternative='greater')
    return odds, p

fig, ax = plt.subplots(figsize=(9.5, 5))
xp = np.arange(len(PERIODS)); w = 0.36
for k, (tgt, off) in enumerate([('NVDA', -w/2), ('QQQ', +w/2)]):
    ors, ps = [], []
    for pname, (s, e) in PERIODS.items():
        o, p = overnight_or(tgt, s, e)
        ors.append(o); ps.append(p)
        print(f"  {tgt} {pname.splitlines()[0]}: OR={o:.2f} p={p:.4f}", flush=True)
    bars = ax.bar(xp + off, ors, w, label=tgt, color=COLORS[tgt], alpha=0.9,
                  edgecolor='black')
    for r, o, p in zip(bars, ors, ps):
        star = '***' if p < 0.01 else ('**' if p < 0.05 else 'n.s.')
        ax.text(r.get_x() + r.get_width()/2, r.get_height() + 0.3,
                f'{o:.1f}\n{star}', ha='center', fontsize = 8.5)
ax.axhline(1.0, color='gray', lw=0.8, ls='--')
ax.text(len(PERIODS) - 0.55, 1.25, 'OR = 1 (no predictability)', fontsize=8, color='gray')
ax.set_xticks(xp); ax.set_xticklabels(PERIODS.keys(), fontsize=9)
ax.set_ylabel('Odds ratio: open-hour tail after BTC overnight crash')
ax.set_title('The barometer: does a Bitcoin crash overnight predict the equity open?')
ax.legend(); plt.tight_layout()
plt.savefig('figures/overnight_OR.png', dpi=150); plt.close()
print("Saved figures/overnight_OR.png", flush=True)

# ═══════════════════════ F3 — HILL CALIBRATION BANDS ════════════════════════
# Values from hill_calibration.py (parametric bootstrap, B=2000); reproduced there.
HILL = [  # (label, nu_fit, obs, lo, hi)
    ('BTC Crypto',  2.5249, 1.9692, 2.1217, 2.5702),
    ('BTC AI',      2.4736, 2.2079, 2.1019, 2.5306),
    ('NVDA Crypto', 2.5224, 2.6794, 2.1257, 2.5725),
    ('NVDA AI',     2.5149, 2.8195, 2.1149, 2.5633),
    ('AMD Crypto',  2.5140, 2.5193, 2.1282, 2.5585),
    ('AMD AI',      2.4412, 2.8087, 2.0723, 2.5050),
    ('QQQ Crypto',  2.9427, 2.9473, 2.3933, 2.8817),
    ('QQQ AI',      2.9261, 3.0399, 2.3676, 2.8763),
]
fig, ax = plt.subplots(figsize=(9, 5.5))
ypos = np.arange(len(HILL))[::-1]
for yp, (lab, nu, obs, lo, hi) in zip(ypos, HILL):
    sym = lab.split()[0]
    inside = lo <= obs <= hi
    ax.plot([lo, hi], [yp, yp], color='gray', lw=5, alpha=0.35, solid_capstyle='round')
    ax.plot(obs, yp, 'o', color=COLORS[sym], markersize=9,
            markeredgecolor='black' if not inside else 'none')
    verdict = ('consistent' if inside else
               ('lighter than t(nu)' if obs > hi else 'heavier than t(nu)'))
    ax.text(3.45, yp, verdict, fontsize=8.5, va='center',
            color='black' if inside else '#B22222')
ax.set_yticks(ypos); ax.set_yticklabels([h[0] for h in HILL], fontsize=9)
ax.set_xlim(1.85, 4.1)
ax.set_xlabel('Hill tail index of standardised residuals (left tail, k = 5%)')
ax.set_title('Where the equivalence ends: observed Hill index vs simulated t($\\hat\\nu$) 95% band\n'
             'Dot inside band: extreme tail consistent with fitted $\\nu$. '
             'Right of band: extreme tail lighter.')
plt.tight_layout()
plt.savefig('figures/hill_calibration.png', dpi=150); plt.close()
print("Saved figures/hill_calibration.png", flush=True)
print("ALL DONE")
