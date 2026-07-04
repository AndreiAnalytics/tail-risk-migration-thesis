"""
perspective_tests2.py — Corrected versions of P1 and P3.

  P1b. HILL on GARCH-STANDARDISED RESIDUALS.
       P1 (Hill on raw returns) estimated the UNCONDITIONAL tail, which mixes
       volatility dynamics with innovation tails — not the object nu describes.
       Here: filter each era with the fitted GARCH-t (warm-started refit),
       Hill on the left tail of z_t = innovation tail = nonparametric nu check.

  P3b. TRUE OVERNIGHT LEAD-LAG using BTC_2018_2025_raw.csv (24/7 coverage).
       The unified dataset had BTC pre-filtered to equity hours, so the previous
       'overnight' window was just the contemporaneous 04:00 bar. Now:
       overnight = BTC bars strictly between NVDA close bar and NVDA open bar
       (both endpoints excluded -> zero overlap with equity trading hours).
       Weekends included in Friday->Monday windows.
"""
import sys, os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gammaln
from numba import njit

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

log = open('perspective_tests2_output.txt', 'w', encoding='utf-8')
sys.stdout = Tee(sys.__stdout__, log)

ERA_DATES = {'Crypto': ('2018-01-01', '2021-12-31'), 'AI': ('2022-01-01', '2025-12-31')}
ERAS = ['Crypto', 'AI']

print("Loading unified data...", flush=True)
raw = pd.read_csv(r'C:\Users\andre\Documents\Bachelor_Thesis\Data\Unified_Market_Data_BTC_2018_2025.csv')
raw['DateTime'] = pd.to_datetime(raw['DateTime'])
raw = raw.sort_values(['Symbol', 'DateTime']).reset_index(drop=True)
raw['Log_Return'] = raw.groupby('Symbol')['VWAP'].transform(lambda x: np.log(x / x.shift(1)))
df = raw.dropna(subset=['Log_Return']).copy()

print("Loading raw 24/7 BTC data...", flush=True)
btc_raw = pd.read_csv(r'C:\Users\andre\Documents\Bachelor_Thesis\Data\BTC_2018_2025_raw.csv')
btc_raw['DateTime'] = pd.to_datetime(btc_raw['DateTime'])
btc_raw = btc_raw.sort_values('DateTime').reset_index(drop=True)
btc_raw['Log_Return'] = np.log(btc_raw['VWAP'] / btc_raw['VWAP'].shift(1))
btc_raw = btc_raw.dropna(subset=['Log_Return']).set_index('DateTime')
print(f"Unified: {len(df):,} rows | BTC raw: {len(btc_raw):,} rows (24/7)\n", flush=True)

def get_y(sym, era):
    s, e = ERA_DATES[era]
    mask = (df['Symbol'] == sym) & (df['DateTime'] >= s) & (df['DateTime'] <= e)
    return df.loc[mask, 'Log_Return'].values * 100

# ── GARCH machinery (same as run_horse_race.py) ────────────────────────────
@njit(cache=True)
def _garch_filter_jit(mu, omega, beta, alpha, y):
    eps = y - mu; T = len(eps)
    s2 = np.empty(T)
    var0 = 0.0
    for i in range(T): var0 += eps[i]**2
    s2[0] = max(var0 / T, 1e-8)
    for t in range(1, T):
        v = omega + alpha*eps[t-1]**2 + beta*s2[t-1]
        s2[t] = min(max(v, 1e-12), 1e6)
    return s2

def garch_negll(params, y):
    mu, omega, beta, alpha, nu = params
    if nu<=2.05 or omega<=0 or alpha<=0 or beta<=0 or alpha+beta>=0.99995: return 1e10
    eps = y - mu; s2 = _garch_filter_jit(mu, omega, beta, alpha, y)
    ll = (gammaln((nu+1)/2) - gammaln(nu/2) - 0.5*np.log(np.pi*(nu-2))
          - 0.5*np.log(s2) - 0.5*(nu+1)*np.log(1+eps**2/((nu-2)*s2)))
    return -np.sum(ll) if np.isfinite(ll.sum()) else 1e10

GARCH_WARM = {
    ('BTC', 'Crypto'): [0.02031, 0.001218, 0.9716, 0.0283, 2.5260],
    ('BTC', 'AI'):     [0.00627, 0.002937, 0.9744, 0.0255, 2.4745],
    ('NVDA','Crypto'): [0.02115, 0.092329, 0.5555, 0.4444, 2.5224],
    ('NVDA','AI'):     [0.02023, 0.148160, 0.5374, 0.4625, 2.5150],
    ('AMD', 'Crypto'): [0.01996, 0.159040, 0.4513, 0.5486, 2.5140],
    ('AMD', 'AI'):     [0.00815, 0.279001, 0.2995, 0.7004, 2.4412],
    ('QQQ', 'Crypto'): [0.01638, 0.000583, 0.9453, 0.0546, 2.9440],
    ('QQQ', 'AI'):     [0.01106, 0.000606, 0.9533, 0.0466, 2.9276],
}

print("Warming up numba JIT...", flush=True)
_garch_filter_jit(0.0, 0.01, 0.9, 0.05, np.random.randn(100).astype(np.float64))
print("Ready.\n", flush=True)

# ═══════════════════════════════════════════════════════════════════════════
# P1b — HILL ON GARCH-STANDARDISED RESIDUALS (conditional innovation tail)
# ═══════════════════════════════════════════════════════════════════════════
print("="*80)
print("P1b — HILL TAIL INDEX on GARCH-standardised residuals z_t (left tail)")
print("  This targets the INNOVATION tail — the same object as nu — ")
print("  nonparametrically. P1-on-raw-returns measured the unconditional tail")
print("  (confounded by vol dynamics) and is superseded by this test.")
print("="*80)

def hill_alpha(losses, k_frac=0.05):
    x = np.sort(losses[losses > 0])[::-1]
    k = max(int(len(x) * k_frac), 10)
    xk = x[k]
    if xk <= 0: return np.nan
    return 1.0 / np.mean(np.log(x[:k] / xk))

def hill_boot(losses, k_frac=0.05, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    a0 = hill_alpha(losses, k_frac)
    boots = np.array([hill_alpha(rng.choice(losses, len(losses), replace=True), k_frac)
                      for _ in range(n_boot)])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return a0, lo, hi, boots

hill_z = {}
print(f"\n  {'Cell':14s}  {'Hill alpha(z)':>13}  {'95% CI':>18}  (GAS nu ref)")
print("  " + "-"*62)
NU_REF = {('BTC','Crypto'):2.1465, ('BTC','AI'):2.2644, ('NVDA','Crypto'):2.3450,
          ('NVDA','AI'):2.2988, ('AMD','Crypto'):2.1007, ('AMD','AI'):2.1347,
          ('QQQ','Crypto'):2.6157, ('QQQ','AI'):2.5577}
for sym in ['BTC', 'NVDA', 'AMD', 'QQQ']:
    for era in ERAS:
        y = get_y(sym, era)
        # warm-started exact refit (0.1s)
        res = minimize(garch_negll, GARCH_WARM[(sym, era)], args=(y,),
                       method='Nelder-Mead',
                       options={'maxiter': 20000, 'xatol': 1e-8, 'fatol': 1e-8})
        mu, om, b, a, nu = res.x
        s2 = _garch_filter_jit(mu, om, b, a, y)
        z = (y - mu) / np.sqrt(s2)
        losses = -z[z < 0]
        a0, lo, hi, boots = hill_boot(losses)
        hill_z[(sym, era)] = (a0, boots)
        print(f"  {sym:4s} {era:8s}  {a0:13.4f}  [{lo:7.4f},{hi:8.4f}]  (nu={NU_REF[(sym,era)]:.4f})",
              flush=True)

print("\n  BOOTSTRAP TEST of innovation-tail gap alpha_BTC - alpha_X per era:")
print(f"  {'Pair':10s}  {'Era':8s}  {'gap':>8}  {'boot p':>8}  verdict")
print("  " + "-"*55)
for other in ['NVDA', 'AMD', 'QQQ']:
    for era in ERAS:
        a_b, boots_b = hill_z[('BTC', era)]
        a_o, boots_o = hill_z[(other, era)]
        gap = a_b - a_o
        gap_boots = boots_b - boots_o
        p = 2 * min(np.mean(gap_boots <= 0), np.mean(gap_boots >= 0))
        p = min(p, 1.0)
        verdict = 'same innovation tail' if p >= 0.05 else 'DIFFERENT'
        print(f"  BTC-{other:5s}  {era:8s}  {gap:+8.4f}  {p:8.4f}  {verdict}", flush=True)
    print()

# ═══════════════════════════════════════════════════════════════════════════
# P3b — TRUE OVERNIGHT LEAD-LAG (24/7 BTC, endpoints excluded)
# ═══════════════════════════════════════════════════════════════════════════
print("="*80)
print("P3b — TRUE OVERNIGHT LEAD-LAG with 24/7 BTC data")
print("  Overnight window: strictly AFTER the equity close bar and strictly")
print("  BEFORE the equity open bar (no shared hours -> genuine prediction).")
print("  Weekend BTC trading included in Friday->Monday windows.")
print("="*80)

for target in ['NVDA', 'AMD', 'QQQ']:
    print(f"\n  === Target: {target} ===")
    for era in ERAS:
        s, e = ERA_DATES[era]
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

        # BTC overnight: bars with close_time(prev) < t < open_time(today).
        # Bar stamped at close_time covers the close hour (excluded by >).
        # Bar stamped at open_time covers the open hour (excluded by <).
        overnight = []; n_bars_list = []
        for i in range(1, len(days)):
            t0 = days['close_time'].iloc[i-1]; t1 = days['open_time'].iloc[i]
            w = btc_raw.loc[(btc_raw.index > t0) & (btc_raw.index < t1), 'Log_Return']
            overnight.append(w.sum() * 100); n_bars_list.append(len(w))
        days = days.iloc[1:].copy()
        days['btc_overnight'] = overnight
        days['n_on_bars'] = n_bars_list
        days = days[days['n_on_bars'] >= 5].copy()   # require a real overnight window

        btc_on_tail  = days['btc_overnight'] < days['btc_overnight'].quantile(0.05)
        tgt_day_tail = days['day_ret'] < days['day_ret'].quantile(0.05)
        tgt_open_tail= days['first_bar_ret'] < days['first_bar_ret'].quantile(0.05)

        def fisher(cond, outcome):
            a = int((cond & outcome).sum());  b = int((cond & ~outcome).sum())
            c = int((~cond & outcome).sum()); d = int((~cond & ~outcome).sum())
            odds, p = stats.fisher_exact([[a, b], [c, d]], alternative='greater')
            p_cond = a / max(a + b, 1); p_uncond = (a + c) / max(a+b+c+d, 1)
            return odds, p, p_cond, p_uncond, a

        med_bars = int(days['n_on_bars'].median())
        print(f"  {era} era: {len(days)} days, median overnight window = {med_bars} BTC hours")
        for out_name, out in [('day tail      ', tgt_day_tail), ('OPEN-hour tail', tgt_open_tail)]:
            odds, p, p_cond, p_unc, nj = fisher(btc_on_tail.values, out.values)
            sig = '***' if p < 0.01 else ('**' if p < 0.05 else ('*' if p < 0.10 else ''))
            print(f"    BTC overnight crash -> {target} {out_name}: "
                  f"P={p_cond:.3f} vs base {p_unc:.3f}  OR={odds:5.2f}  p={p:.4f} {sig}  (n_joint={nj})")

        # Reverse: target day tail -> BTC following night (strict window again)
        nxt = []
        for i in range(len(days) - 1):
            t0 = days['close_time'].iloc[i]; t1 = days['open_time'].iloc[i+1]
            w = btc_raw.loc[(btc_raw.index > t0) & (btc_raw.index < t1), 'Log_Return']
            nxt.append(w.sum() * 100 if len(w) >= 5 else np.nan)
        rev = days.iloc[:-1].copy()
        rev['btc_next_night'] = nxt
        rev = rev.dropna(subset=['btc_next_night'])
        btc_nn_tail = rev['btc_next_night'] < rev['btc_next_night'].quantile(0.05)
        tgt_dt = rev['day_ret'] < rev['day_ret'].quantile(0.05)
        odds, p, p_cond, p_unc, nj = fisher(tgt_dt.values, btc_nn_tail.values)
        sig = '***' if p < 0.01 else ('**' if p < 0.05 else ('*' if p < 0.10 else ''))
        print(f"    REVERSE: {target} day tail -> BTC next night   : "
              f"P={p_cond:.3f} vs base {p_unc:.3f}  OR={odds:5.2f}  p={p:.4f} {sig}  (n_joint={nj})")

print("\nALL DONE. Output: perspective_tests2_output.txt")
log.close()
