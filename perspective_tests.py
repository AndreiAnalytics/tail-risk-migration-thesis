"""
perspective_tests.py — Three methodologically independent angles on the
tail-convergence claim. Each targets a specific weakness:

  P1. HILL TAIL INDEX (nonparametric). For t-distributed tails the Hill
      index estimates the same tail exponent as nu. If BTC/NVDA converge
      under Hill too, the result is model-free, not a GAS artifact.
      Bootstrap CIs + bootstrap test of the BTC-NVDA gap per era.

  P2. CO-EXCEEDANCE LOGIT with market control (Bae-Karolyi-Stulz 2003).
      The Clayton copula showed BTC-NVDA and BTC-QQQ tail dependence rose
      equally -> confounded by market-wide integration. Logit of
      NVDA_tail on BTC_tail CONTROLLING for QQQ_tail isolates the
      BTC-specific channel per era.

  P3. OVERNIGHT LEAD-LAG TAIL TEST (directionality). BTC trades 24/7,
      NVDA only market hours. If tail risk MIGRATES crypto -> AI equity,
      BTC overnight crashes should predict NVDA tail events at the next
      open. Fisher exact test + odds ratios per era, both directions.
"""
import sys, os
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

log = open('perspective_tests_output.txt', 'w', encoding='utf-8')
sys.stdout = Tee(sys.__stdout__, log)

ERA_DATES = {'Crypto': ('2018-01-01', '2021-12-31'), 'AI': ('2022-01-01', '2025-12-31')}
ERAS = ['Crypto', 'AI']

print("Loading data...", flush=True)
DATA_PATH = r'C:\Users\andre\Documents\Bachelor_Thesis\Data\Unified_Market_Data_BTC_2018_2025.csv'
raw = pd.read_csv(DATA_PATH)
raw['DateTime'] = pd.to_datetime(raw['DateTime'])
raw = raw.sort_values(['Symbol', 'DateTime']).reset_index(drop=True)
raw['Log_Return'] = raw.groupby('Symbol')['VWAP'].transform(lambda x: np.log(x / x.shift(1)))
df = raw.dropna(subset=['Log_Return']).copy()
print(f"Loaded {len(df):,} rows.\n", flush=True)

def get_y(sym, era):
    s, e = ERA_DATES[era]
    mask = (df['Symbol'] == sym) & (df['DateTime'] >= s) & (df['DateTime'] <= e)
    return df.loc[mask, 'Log_Return'].values * 100

def get_daily(sym, era):
    """Daily log returns (%) indexed by date."""
    s, e = ERA_DATES[era]
    mask = (df['Symbol'] == sym) & (df['DateTime'] >= s) & (df['DateTime'] <= e)
    sub = df.loc[mask, ['DateTime', 'Log_Return']].copy()
    sub['Date'] = sub['DateTime'].dt.date
    return sub.groupby('Date')['Log_Return'].sum() * 100

# ═══════════════════════════════════════════════════════════════════════════
# P1 — HILL TAIL INDEX (left tail, model-free)
# ═══════════════════════════════════════════════════════════════════════════
print("="*80)
print("P1 — HILL TAIL INDEX on hourly losses (left tail), k = top 5% order stats")
print("  For t-tails, Hill alpha estimates the same tail exponent as GAS nu.")
print("  GAS-t said (AI era): BTC nu=2.26, NVDA nu=2.30, QQQ nu=2.56")
print("="*80)

def hill_alpha(losses, k_frac=0.05):
    """Hill estimator on positive losses. Returns alpha (tail index)."""
    x = np.sort(losses[losses > 0])[::-1]          # descending
    k = max(int(len(x) * k_frac), 10)
    xk = x[k]                                       # threshold order statistic
    if xk <= 0: return np.nan
    return 1.0 / np.mean(np.log(x[:k] / xk))

def hill_boot(losses, k_frac=0.05, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    a0 = hill_alpha(losses, k_frac)
    boots = np.array([hill_alpha(rng.choice(losses, len(losses), replace=True), k_frac)
                      for _ in range(n_boot)])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return a0, lo, hi, boots

hill = {}
print(f"\n  {'Cell':14s}  {'Hill alpha':>10}  {'95% CI':>18}  (GAS nu for reference)")
print("  " + "-"*65)
NU_REF = {('BTC','Crypto'):2.1465, ('BTC','AI'):2.2644, ('NVDA','Crypto'):2.3450,
          ('NVDA','AI'):2.2988, ('AMD','Crypto'):2.1007, ('AMD','AI'):2.1347,
          ('QQQ','Crypto'):2.6157, ('QQQ','AI'):2.5577}
for sym in ['BTC', 'NVDA', 'AMD', 'QQQ']:
    for era in ERAS:
        y = get_y(sym, era)
        losses = -y[y < 0]
        a0, lo, hi, boots = hill_boot(losses)
        hill[(sym, era)] = (a0, boots)
        print(f"  {sym:4s} {era:8s}  {a0:10.4f}  [{lo:7.4f},{hi:8.4f}]  (nu={NU_REF[(sym,era)]:.4f})",
              flush=True)

print("\n  BOOTSTRAP TEST of Hill gap |alpha_BTC - alpha_X| per era:")
print(f"  {'Pair':10s}  {'Era':8s}  {'gap':>8}  {'boot p (gap=0)':>15}  verdict")
print("  " + "-"*60)
rng = np.random.default_rng(7)
for other in ['NVDA', 'AMD', 'QQQ']:
    for era in ERAS:
        a_b, boots_b = hill[('BTC', era)]
        a_o, boots_o = hill[(other, era)]
        gap = a_b - a_o
        # bootstrap distribution of the gap; p = 2*min(P(gap<=0), P(gap>=0))
        gap_boots = boots_b - boots_o
        p = 2 * min(np.mean(gap_boots <= 0), np.mean(gap_boots >= 0))
        p = min(p, 1.0)
        verdict = 'same tail index' if p >= 0.05 else 'DIFFERENT'
        print(f"  BTC-{other:5s}  {era:8s}  {gap:+8.4f}  {p:15.4f}  {verdict}", flush=True)
    print()

# ═══════════════════════════════════════════════════════════════════════════
# P2 — CO-EXCEEDANCE LOGIT WITH MARKET CONTROL (daily)
# ═══════════════════════════════════════════════════════════════════════════
print("="*80)
print("P2 — CO-EXCEEDANCE LOGIT (Bae-Karolyi-Stulz): NVDA_tail ~ BTC_tail + QQQ_tail")
print("  Isolates the BTC-specific tail channel after controlling for")
print("  market-wide (QQQ) tail events. Daily returns, tail = bottom 5% per era.")
print("="*80)

for era in ERAS:
    d_btc = get_daily('BTC', era); d_nvda = get_daily('NVDA', era); d_qqq = get_daily('QQQ', era)
    j = d_btc.to_frame('BTC').join(d_nvda.to_frame('NVDA'), how='inner')\
             .join(d_qqq.to_frame('QQQ'), how='inner').dropna()
    T = len(j)
    tails = {c: (j[c] < j[c].quantile(0.05)).astype(int) for c in ['BTC', 'NVDA', 'QQQ']}
    tb, tn, tq = tails['BTC'].values, tails['NVDA'].values, tails['QQQ'].values

    # Conditional probability table
    base = tn.mean()
    p_btc_only  = tn[(tb==1)&(tq==0)].mean() if ((tb==1)&(tq==0)).sum() > 0 else np.nan
    p_qqq_only  = tn[(tb==0)&(tq==1)].mean() if ((tb==0)&(tq==1)).sum() > 0 else np.nan
    p_both      = tn[(tb==1)&(tq==1)].mean() if ((tb==1)&(tq==1)).sum() > 0 else np.nan
    p_neither   = tn[(tb==0)&(tq==0)].mean() if ((tb==0)&(tq==0)).sum() > 0 else np.nan

    print(f"\n  --- {era} era (T={T} days, {tn.sum()} NVDA tail events) ---")
    print(f"  P(NVDA tail)                     = {base:.4f}  (baseline, ~0.05 by construction)")
    print(f"  P(NVDA tail | BTC only, no QQQ)  = {p_btc_only:.4f}   n={( (tb==1)&(tq==0) ).sum()}")
    print(f"  P(NVDA tail | QQQ only, no BTC)  = {p_qqq_only:.4f}   n={( (tb==0)&(tq==1) ).sum()}")
    print(f"  P(NVDA tail | BTC and QQQ)       = {p_both:.4f}   n={( (tb==1)&(tq==1) ).sum()}")
    print(f"  P(NVDA tail | neither)           = {p_neither:.4f}   n={( (tb==0)&(tq==0) ).sum()}")

    # Logit with both regressors
    try:
        import statsmodels.api as sm
        X = sm.add_constant(np.column_stack([tb, tq]))
        m = sm.Logit(tn, X).fit(disp=0)
        b_btc, b_qqq = m.params[1], m.params[2]
        p_btc, p_qqq = m.pvalues[1], m.pvalues[2]
        print(f"  Logit: beta_BTC={b_btc:+.3f} (OR={np.exp(b_btc):.2f}, p={p_btc:.4f})  "
              f"beta_QQQ={b_qqq:+.3f} (OR={np.exp(b_qqq):.2f}, p={p_qqq:.4f})")
        sig = "BTC channel SIGNIFICANT after QQQ control" if p_btc < 0.05 else \
              "BTC channel NOT significant after QQQ control"
        print(f"  -> {sig}")
    except Exception as e:
        print(f"  [logit failed: {e}]")

# Same regression for AMD as target (semiconductor robustness)
print("\n  --- Robustness: same logit with AMD as target ---")
for era in ERAS:
    d_btc = get_daily('BTC', era); d_amd = get_daily('AMD', era); d_qqq = get_daily('QQQ', era)
    j = d_btc.to_frame('BTC').join(d_amd.to_frame('AMD'), how='inner')\
             .join(d_qqq.to_frame('QQQ'), how='inner').dropna()
    tb = (j['BTC'] < j['BTC'].quantile(0.05)).astype(int).values
    ta = (j['AMD'] < j['AMD'].quantile(0.05)).astype(int).values
    tq = (j['QQQ'] < j['QQQ'].quantile(0.05)).astype(int).values
    try:
        import statsmodels.api as sm
        X = sm.add_constant(np.column_stack([tb, tq]))
        m = sm.Logit(ta, X).fit(disp=0)
        print(f"  {era:8s}: beta_BTC={m.params[1]:+.3f} (OR={np.exp(m.params[1]):.2f}, "
              f"p={m.pvalues[1]:.4f})  beta_QQQ={m.params[2]:+.3f} (p={m.pvalues[2]:.4f})")
    except Exception as e:
        print(f"  {era}: [logit failed: {e}]")

# ═══════════════════════════════════════════════════════════════════════════
# P3 — OVERNIGHT LEAD-LAG TAIL TEST (directionality)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("P3 — OVERNIGHT LEAD-LAG: does a BTC overnight crash predict an NVDA")
print("  tail event the next trading day? BTC trades 24/7; its overnight window")
print("  (NVDA close -> NVDA open) is unobserved by equity markets until open.")
print("  This is the only test here with a clean temporal ARROW.")
print("="*80)

btc_all = df[df['Symbol'] == 'BTC'][['DateTime', 'Log_Return']].copy()
btc_all = btc_all.set_index('DateTime').sort_index()

for target in ['NVDA', 'QQQ']:
    print(f"\n  === Target: {target} ===")
    for era in ERAS:
        s, e = ERA_DATES[era]
        tgt = df[(df['Symbol'] == target) & (df['DateTime'] >= s) & (df['DateTime'] <= e)].copy()
        tgt['Date'] = tgt['DateTime'].dt.date

        # Per trading day: first/last bar time, day return, first-bar return
        days = []
        for date, grp in tgt.groupby('Date'):
            grp = grp.sort_values('DateTime')
            days.append(dict(date=date, open_time=grp['DateTime'].iloc[0],
                             close_time=grp['DateTime'].iloc[-1],
                             day_ret=grp['Log_Return'].sum() * 100,
                             first_bar_ret=grp['Log_Return'].iloc[0] * 100))
        days = pd.DataFrame(days).sort_values('date').reset_index(drop=True)

        # BTC overnight return: previous close_time -> today open_time
        overnight = []
        for i in range(1, len(days)):
            t0 = days['close_time'].iloc[i-1]; t1 = days['open_time'].iloc[i]
            r = btc_all.loc[(btc_all.index > t0) & (btc_all.index <= t1), 'Log_Return'].sum() * 100
            overnight.append(r)
        days = days.iloc[1:].copy()
        days['btc_overnight'] = overnight

        # Tail flags (within era)
        btc_on_tail = days['btc_overnight'] < days['btc_overnight'].quantile(0.05)
        tgt_day_tail = days['day_ret'] < days['day_ret'].quantile(0.05)
        tgt_open_tail = days['first_bar_ret'] < days['first_bar_ret'].quantile(0.05)

        def fisher(cond, outcome):
            a = int((cond & outcome).sum());  b = int((cond & ~outcome).sum())
            c = int((~cond & outcome).sum()); d = int((~cond & ~outcome).sum())
            odds, p = stats.fisher_exact([[a, b], [c, d]], alternative='greater')
            p_cond = a / max(a + b, 1); p_uncond = (a + c) / max(a+b+c+d, 1)
            return odds, p, p_cond, p_uncond, a

        for out_name, out in [('day tail', tgt_day_tail), ('OPEN-hour tail', tgt_open_tail)]:
            odds, p, p_cond, p_unc, n_joint = fisher(btc_on_tail.values, out.values)
            sig = '***' if p < 0.01 else ('**' if p < 0.05 else ('*' if p < 0.10 else ''))
            print(f"  {era:8s}  BTC overnight crash -> {target} {out_name:15s}: "
                  f"P={p_cond:.3f} vs base {p_unc:.3f}  OR={odds:5.2f}  p={p:.4f} {sig}  (n_joint={n_joint})")

        # REVERSE direction: target day tail -> BTC following-night tail
        # BTC night AFTER day t = close_time(t) -> open_time(t+1)
        nxt = []
        for i in range(len(days) - 1):
            t0 = days['close_time'].iloc[i]; t1 = days['open_time'].iloc[i+1]
            r = btc_all.loc[(btc_all.index > t0) & (btc_all.index <= t1), 'Log_Return'].sum() * 100
            nxt.append(r)
        rev = days.iloc[:-1].copy()
        rev['btc_next_night'] = nxt
        btc_nn_tail = rev['btc_next_night'] < rev['btc_next_night'].quantile(0.05)
        tgt_dt = (rev['day_ret'] < rev['day_ret'].quantile(0.05))
        odds, p, p_cond, p_unc, n_joint = fisher(tgt_dt.values, btc_nn_tail.values)
        sig = '***' if p < 0.01 else ('**' if p < 0.05 else ('*' if p < 0.10 else ''))
        print(f"  {era:8s}  REVERSE: {target} day tail -> BTC next-night tail : "
              f"P={p_cond:.3f} vs base {p_unc:.3f}  OR={odds:5.2f}  p={p:.4f} {sig}  (n_joint={n_joint})")

print("\nALL DONE. Output: perspective_tests_output.txt")
log.close()
