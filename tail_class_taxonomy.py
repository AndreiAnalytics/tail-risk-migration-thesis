"""
tail_class_taxonomy.py — Complete pairwise tail-class classification.

The thesis in one sentence: "NVDA used to be closer to QQQ, now it is closer
to BTC." That requires the pairs we never tested: NVDA-QQQ, NVDA-AMD, AMD-QQQ.

Deliverables:
  T1. Full 6-pair x 2-era LR matrix -> tail-class partition per era.
  T2. NVDA allegiance figure: rolling |nu_NVDA - nu_BTC| minus
      |nu_NVDA - nu_QQQ| (negative = closer to BTC). Rolling nu saved to CSV.
"""
import sys, os, time
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gammaln
from numba import njit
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

log = open('tail_class_taxonomy_output.txt', 'w', encoding='utf-8')
sys.stdout = Tee(sys.__stdout__, log)

COLORS = {'BTC': '#F7931A', 'NVDA': '#76B900', 'AMD': '#ED1C24', 'QQQ': '#0066CC'}
ASSETS = ['BTC', 'NVDA', 'AMD', 'QQQ']
ERA_DATES = {'Crypto': ('2018-01-01', '2021-12-31'), 'AI': ('2022-01-01', '2025-12-31')}
ERAS = ['Crypto', 'AI']
NU_CONFIRMED = {
    ('BTC', 'Crypto'): 2.1465, ('BTC', 'AI'): 2.2644,
    ('NVDA', 'Crypto'): 2.3450, ('NVDA', 'AI'): 2.2988,
    ('AMD', 'Crypto'): 2.1007, ('AMD', 'AI'): 2.1347,
    ('QQQ', 'Crypto'): 2.6157, ('QQQ', 'AI'): 2.5577,
}
os.makedirs('figures', exist_ok=True)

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

@njit(cache=True)
def _gas_filter_jit(mu, omega, beta, alpha, nu, y):
    T = len(y)
    f = np.empty(T); s2 = np.empty(T)
    var0 = 0.0
    for i in range(T): var0 += (y[i] - mu)**2
    var0 = max(var0 / T, 1e-8)
    f[0] = np.log(var0); s2[0] = var0
    for t in range(1, T):
        e = y[t-1] - mu
        u = (nu+1)*e*e/((nu-2)*s2[t-1]+e*e) - 1
        f[t] = omega + beta*f[t-1] + alpha*u
        v = np.exp(f[t])
        s2[t] = min(max(v, 1e-12), 1e6)
    return f, s2

def neg_loglik_mu(params, y):
    mu, omega, beta, alpha, nu = params
    if nu<=2.05 or abs(beta)>=0.9999 or alpha<=0: return 1e10
    eps = y - mu; f, s2 = _gas_filter_jit(mu, omega, beta, alpha, nu, y)
    ll = (gammaln((nu+1)/2) - gammaln(nu/2) - 0.5*np.log(np.pi*(nu-2))
          - 0.5*f - 0.5*(nu+1)*np.log(1+eps**2/((nu-2)*s2)))
    return -np.sum(ll) if np.isfinite(ll.sum()) else 1e10

def fit_gas_mu(y):
    v0 = max(np.var(y), 1e-8); lv0 = np.log(v0)
    y_mean = float(np.mean(y))
    best_val = np.inf; best_res = None
    for mu0 in [0.0, y_mean]:
        for b0 in [0.70, 0.85, 0.92, 0.96, 0.99]:
            for a0 in [0.02, 0.05, 0.10, 0.20]:
                if a0 + b0 >= 0.9999: continue
                om0 = (1 - b0) * lv0
                for n0 in [2.1, 2.5, 3.5, 5.0, 8.0, 15.0]:
                    try:
                        res = minimize(neg_loglik_mu, [mu0, om0, b0, a0, n0],
                                       args=(y,), method='Nelder-Mead',
                                       options={'maxiter': 50000, 'xatol': 1e-8, 'fatol': 1e-8})
                        if res.fun < best_val:
                            best_val, best_res = res.fun, res
                    except Exception:
                        pass
    return best_res

def gas_mu_restricted_nll(params, yA, yB):
    muA, omA, bA, aA, muB, omB, bB, aB, nu = params
    if nu<=2.05 or abs(bA)>=0.9999 or aA<=0 or abs(bB)>=0.9999 or aB<=0: return 1e10
    return neg_loglik_mu([muA,omA,bA,aA,nu], yA) + neg_loglik_mu([muB,omB,bB,aB,nu], yB)

def lr_test(resA, resB, yA, yB):
    llA = -resA.fun; llB = -resB.fun
    pA = resA.x; pB = resB.x
    nu0 = (pA[4] + pB[4]) / 2
    init = [pA[0],pA[1],pA[2],pA[3], pB[0],pB[1],pB[2],pB[3], nu0]
    r = minimize(gas_mu_restricted_nll, init, args=(yA, yB), method='Nelder-Mead',
                 options={'maxiter': 50000, 'xatol': 1e-7, 'fatol': 1e-7})
    lr = max(2*(llA + llB + r.fun), 0.0)
    return lr, 1 - stats.chi2.cdf(lr, df=1)

print("Warming up numba JIT...", flush=True)
_gas_filter_jit(0.0, 0.01, 0.95, 0.05, 4.0, np.random.randn(100).astype(np.float64))
print("Ready.\n", flush=True)

# ── Fit all 8 cells (validated) ────────────────────────────────────────────
print("Fitting 8 era cells (full grid, validated)...")
fits = {}
for sym in ASSETS:
    for era in ERAS:
        t0 = time.time()
        res = fit_gas_mu(get_y(sym, era))
        fits[(sym, era)] = res
        conf = NU_CONFIRMED[(sym, era)]
        flag = 'OK' if abs(res.x[4] - conf) < 0.02 else '*** MISMATCH'
        print(f"  {sym:4s} {era:8s}  nu={res.x[4]:.4f}  ({conf:.4f})  {flag}  ({time.time()-t0:.0f}s)",
              flush=True)

# ═══════════════════════════════════════════════════════════════════════════
# T1 — FULL PAIRWISE LR MATRIX
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("T1 — COMPLETE PAIRWISE TAIL-CLASS TESTS (all 6 pairs x 2 eras)")
print("="*80)

PAIRS = [('BTC','NVDA'), ('BTC','AMD'), ('BTC','QQQ'),
         ('NVDA','AMD'), ('NVDA','QQQ'), ('AMD','QQQ')]

pmat = {}
print(f"\n  {'Pair':12s}  {'Era':8s}  {'nu_A':>7}  {'nu_B':>7}  {'gap':>6}  {'LR':>8}  {'p':>8}  verdict")
print("  " + "-"*72)
for sA, sB in PAIRS:
    for era in ERAS:
        yA = get_y(sA, era); yB = get_y(sB, era)
        lr, p = lr_test(fits[(sA, era)], fits[(sB, era)], yA, yB)
        nA = fits[(sA, era)].x[4]; nB = fits[(sB, era)].x[4]
        verdict = 'same class' if p >= 0.05 else 'DIFFERENT'
        pmat[(sA, sB, era)] = p
        print(f"  {sA}-{sB:6s}  {era:8s}  {nA:7.4f}  {nB:7.4f}  {abs(nA-nB):6.4f}  "
              f"{lr:8.3f}  {p:8.4f}  {verdict}", flush=True)
    print()

# Partition summary
print("  TAIL-CLASS PARTITION (same-class links at 5% level):")
for era in ERAS:
    links = [f"{sA}~{sB}" for sA, sB in PAIRS if pmat[(sA, sB, era)] >= 0.05]
    print(f"    {era:8s}: " + (", ".join(links) if links else "all different"))

print("\n  THE HEADLINE CELLS:")
print(f"    NVDA-QQQ Crypto: p={pmat[('NVDA','QQQ','Crypto')]:.4f}  "
      f"('NVDA was a normal tech stock' <-> same class as QQQ)")
print(f"    NVDA-QQQ AI:     p={pmat[('NVDA','QQQ','AI')]:.4f}")
print(f"    NVDA-BTC Crypto: p={pmat[('BTC','NVDA','Crypto')]:.4f}")
print(f"    NVDA-BTC AI:     p={pmat[('BTC','NVDA','AI')]:.4f}  "
      f"('now purely speculative' <-> same class as BTC)")

# ═══════════════════════════════════════════════════════════════════════════
# T2 — NVDA ALLEGIANCE FIGURE (rolling nu distances)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("T2 — NVDA tail-class allegiance: rolling d(NVDA,BTC) vs d(NVDA,QQQ)")
print("="*80)

ROLL_WINDOW_DAYS = 365; ROLL_STEP_DAYS = 30

def fit_gas_warm(y, x0):
    try:
        res = minimize(neg_loglik_mu, x0, args=(y,), method='Nelder-Mead',
                       options={'maxiter': 20000, 'xatol': 1e-7, 'fatol': 1e-7})
        return res
    except Exception:
        return None

rolling_nu = {}
for sym in ASSETS:
    print(f"  Rolling nu for {sym}...", end=' ', flush=True)
    sym_df = df[df['Symbol'] == sym]
    rets = sym_df['Log_Return'].values * 100
    dt_series = sym_df['DateTime'].reset_index(drop=True)
    start_dt = dt_series.min(); end_dt = dt_series.max()
    win_start = start_dt
    x_warm = [float(np.mean(rets)), 0.01, 0.96, 0.04, 3.0]
    pts = []
    while True:
        win_end = win_start + pd.Timedelta(days=ROLL_WINDOW_DAYS)
        if win_end > end_dt: break
        mask = (dt_series >= win_start) & (dt_series < win_end)
        y_win = rets[mask.values]
        if len(y_win) >= 200:
            res = fit_gas_warm(y_win, x_warm)
            if res is not None and res.fun < 1e9:
                nu_w = max(2.05, min(res.x[4], 30.0))
                pts.append((win_start + pd.Timedelta(days=ROLL_WINDOW_DAYS//2), float(nu_w)))
                x_warm = list(res.x)
        win_start += pd.Timedelta(days=ROLL_STEP_DAYS)
    rolling_nu[sym] = pts
    print(f"{len(pts)} windows", flush=True)

# Save to CSV for reuse
rows = []
for sym, pts in rolling_nu.items():
    for d, nu in pts:
        rows.append(dict(symbol=sym, window_mid=d, nu=nu))
pd.DataFrame(rows).to_csv('rolling_nu_series.csv', index=False)
print("  Saved rolling_nu_series.csv", flush=True)

def nu_series(sym):
    pts = rolling_nu[sym]
    return pd.Series([nu for _, nu in pts], index=[d for d, _ in pts])

s_btc = nu_series('BTC'); s_nvda = nu_series('NVDA'); s_qqq = nu_series('QQQ')
common = s_btc.index.intersection(s_nvda.index).intersection(s_qqq.index)
d_btc = (s_nvda[common] - s_btc[common]).abs()
d_qqq = (s_nvda[common] - s_qqq[common]).abs()
allegiance = d_btc - d_qqq   # negative = closer to BTC

# Smooth with 3-window MA for readability
alle_s = allegiance.rolling(3, center=True).mean()

fig, ax = plt.subplots(figsize=(12, 5))
ax.fill_between(common, alle_s.values, 0, where=(alle_s.values <= 0),
                color=COLORS['BTC'], alpha=0.35, label='closer to BTC')
ax.fill_between(common, alle_s.values, 0, where=(alle_s.values > 0),
                color=COLORS['QQQ'], alpha=0.35, label='closer to QQQ')
ax.plot(common, alle_s.values, color='black', lw=1.4)
ax.axhline(0, color='gray', lw=0.8)
ax.axvline(pd.Timestamp('2022-01-01'), color='gray', ls='--', lw=1, label='AI era start')
ax.axvline(pd.Timestamp('2023-04-01'), color='red', ls=':', lw=1.4, label='NVDA tail break')
ax.set_ylabel('|nu_NVDA - nu_BTC|  -  |nu_NVDA - nu_QQQ|')
ax.set_xlabel('Rolling window midpoint')
ax.set_title("NVDA's tail-class allegiance (rolling 1-yr GAS-t nu, 3-window MA)\n"
             "Below zero: NVDA's tail is closer to Bitcoin's than to the index's")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig('figures/nvda_allegiance.png', dpi=150); plt.close()
print("  Saved figures/nvda_allegiance.png", flush=True)

# Era shares
for era, (s, e) in ERA_DATES.items():
    m = (common >= pd.Timestamp(s)) & (common <= pd.Timestamp(e))
    share = np.mean(allegiance[m] < 0) if m.sum() > 0 else np.nan
    print(f"  {era:8s}: NVDA closer to BTC in {share*100:.0f}% of windows "
          f"(mean allegiance {allegiance[m].mean():+.4f})")

print("\nALL DONE. Output: tail_class_taxonomy_output.txt | figures/nvda_allegiance.png")
log.close()
