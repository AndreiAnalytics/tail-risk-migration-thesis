"""
narrative_tests.py — Completes the test matrix needed to unify the thesis narrative.

Missing pieces this script fills:
  A. LR tests in the CRYPTO era (BTC=NVDA, BTC=AMD, BTC=QQQ).
     The convergence claim requires Crypto-era REJECTION + AI-era NON-rejection.
     Nobody ever ran the Crypto-era test.
  B. LR test BTC=AMD (both eras). If AMD is also in BTC's tail class,
     the story becomes "AI-semiconductor tail class", reconciling the
     broad copula result with the specific nu result.
  C. Sub-era analysis around the data-identified NVDA break (2023-04):
     early-AI (2022-01..2023-03) vs late-AI (2023-04..2025-12).
     Reconciles rolling-vs-static tension; tests whether "AI era convergence"
     is really "2022 bear-market comovement".
  D. Rolling-nu GAP figure + nu-path correlation per era
     (shared tail dynamics, not just level convergence).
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

log = open('narrative_tests_output.txt', 'w', encoding='utf-8')
sys.stdout = Tee(sys.__stdout__, log)

COLORS = {'BTC': '#F7931A', 'NVDA': '#76B900', 'AMD': '#ED1C24', 'QQQ': '#0066CC'}
ASSETS = ['BTC', 'NVDA', 'AMD', 'QQQ']
ERA_DATES = {'Crypto': ('2018-01-01', '2021-12-31'), 'AI': ('2022-01-01', '2025-12-31')}
SUB_ERAS = {'earlyAI': ('2022-01-01', '2023-03-31'), 'lateAI': ('2023-04-01', '2025-12-31')}
ERAS = ['Crypto', 'AI']
os.makedirs('figures', exist_ok=True)

# Known confirmed estimates from run_horse_race.py full-grid runs (sanity check)
NU_CONFIRMED = {
    ('BTC', 'Crypto'): 2.1465, ('BTC', 'AI'): 2.2644,
    ('NVDA', 'Crypto'): 2.3450, ('NVDA', 'AI'): 2.2988,
    ('AMD', 'Crypto'): 2.1007, ('AMD', 'AI'): 2.1347,
    ('QQQ', 'Crypto'): 2.6157, ('QQQ', 'AI'): 2.5577,
}

print("Loading data...", flush=True)
DATA_PATH = r'C:\Users\andre\Documents\Bachelor_Thesis\Data\Unified_Market_Data_BTC_2018_2025.csv'
raw = pd.read_csv(DATA_PATH)
raw['DateTime'] = pd.to_datetime(raw['DateTime'])
raw = raw.sort_values(['Symbol', 'DateTime']).reset_index(drop=True)
raw['Log_Return'] = raw.groupby('Symbol')['VWAP'].transform(lambda x: np.log(x / x.shift(1)))
df = raw.dropna(subset=['Log_Return']).copy()
print(f"Loaded {len(df):,} rows.\n", flush=True)

def get_y_range(sym, start, end):
    mask = (df['Symbol'] == sym) & (df['DateTime'] >= start) & (df['DateTime'] <= end)
    return df.loc[mask, 'Log_Return'].values * 100

def get_y(sym, era):
    s, e = ERA_DATES[era]
    return get_y_range(sym, s, e)

# ── GAS-t(mu) machinery (identical to run_horse_race.py) ──────────────────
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
    """Full grid search, same as run_horse_race.py (240 starts)."""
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
    """LR test H0: nu_A = nu_B. Returns (LR, p, nu_shared)."""
    llA = -resA.fun; llB = -resB.fun
    pA = resA.x; pB = resB.x
    nu0 = (pA[4] + pB[4]) / 2
    init = [pA[0],pA[1],pA[2],pA[3], pB[0],pB[1],pB[2],pB[3], nu0]
    r = minimize(gas_mu_restricted_nll, init, args=(yA, yB), method='Nelder-Mead',
                 options={'maxiter': 50000, 'xatol': 1e-7, 'fatol': 1e-7})
    lr = max(2*(llA + llB + r.fun), 0.0)
    pval = 1 - stats.chi2.cdf(lr, df=1)
    return lr, pval, r.x[8]

print("Warming up numba JIT...", flush=True)
_gas_filter_jit(0.0, 0.01, 0.95, 0.05, 4.0, np.random.randn(100).astype(np.float64))
print("JIT ready.\n", flush=True)

# ═══════════════════════════════════════════════════════════════════════════
# Fit all needed cells (full grid, validates against confirmed values)
# ═══════════════════════════════════════════════════════════════════════════
print("="*80)
print("FITTING: 8 era cells (validated against confirmed run) + 4 sub-era cells")
print("="*80)

fits = {}
cells = [(sym, era) for sym in ASSETS for era in ERAS]
for sym, era in cells:
    t0 = time.time()
    y = get_y(sym, era)
    res = fit_gas_mu(y)
    fits[(sym, era)] = res
    nu_h = res.x[4]
    conf = NU_CONFIRMED[(sym, era)]
    flag = 'OK' if abs(nu_h - conf) < 0.02 else '*** MISMATCH vs confirmed run'
    print(f"  {sym:4s} {era:8s}  nu={nu_h:.4f}  (confirmed {conf:.4f})  {flag}  ({time.time()-t0:.0f}s)",
          flush=True)

# Sub-era fits: BTC, NVDA, AMD, QQQ in earlyAI / lateAI
for sym in ASSETS:
    for sub, (s, e) in SUB_ERAS.items():
        t0 = time.time()
        y = get_y_range(sym, s, e)
        res = fit_gas_mu(y)
        fits[(sym, sub)] = res
        print(f"  {sym:4s} {sub:8s}  nu={res.x[4]:.4f}  T={len(y)}  ({time.time()-t0:.0f}s)", flush=True)

# ═══════════════════════════════════════════════════════════════════════════
# A + B — FULL LR TEST MATRIX (both eras, three pairs)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("SECTION A/B — FULL LR TEST MATRIX  (H0: nu_BTC = nu_X)")
print("  Convergence story REQUIRES: Crypto era -> REJECT, AI era -> NOT reject")
print("="*80)
print(f"\n  {'Pair':10s}  {'Era':8s}  {'nu_BTC':>7}  {'nu_X':>7}  {'gap':>6}  {'LR':>8}  {'p':>8}  verdict")
print("  " + "-"*75)

matrix = {}
for other in ['NVDA', 'AMD', 'QQQ']:
    for era in ERAS:
        yA = get_y('BTC', era); yB = get_y(other, era)
        rA = fits[('BTC', era)]; rB = fits[(other, era)]
        lr, p, nu_sh = lr_test(rA, rB, yA, yB)
        gap = abs(rA.x[4] - rB.x[4])
        verdict = 'same class' if p >= 0.05 else 'DIFFERENT'
        matrix[(other, era)] = dict(lr=lr, p=p, gap=gap)
        print(f"  BTC-{other:5s}  {era:8s}  {rA.x[4]:7.4f}  {rB.x[4]:7.4f}  {gap:6.4f}  "
              f"{lr:8.3f}  {p:8.4f}  {verdict}", flush=True)
    print()

print("  CONVERGENCE VERDICT PER PAIR:")
for other in ['NVDA', 'AMD', 'QQQ']:
    p_cr = matrix[(other, 'Crypto')]['p']; p_ai = matrix[(other, 'AI')]['p']
    if p_cr < 0.05 and p_ai >= 0.05:
        v = "TRUE CONVERGENCE (different -> same)"
    elif p_cr >= 0.05 and p_ai >= 0.05:
        v = "ALWAYS SAME CLASS (no convergence event)"
    elif p_cr < 0.05 and p_ai < 0.05:
        v = "ALWAYS DIFFERENT (no convergence)"
    else:
        v = "DIVERGENCE (same -> different)"
    print(f"    BTC-{other}: Crypto p={p_cr:.4f}, AI p={p_ai:.4f}  ->  {v}")

# ═══════════════════════════════════════════════════════════════════════════
# C — SUB-ERA ANALYSIS around the data-identified break (2023-04)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("SECTION C — SUB-ERA LR TESTS  (split at NVDA's identified break 2023-04)")
print("  earlyAI = 2022-01..2023-03 (rate shock / crypto winter)")
print("  lateAI  = 2023-04..2025-12 (pure AI boom)")
print("  If BTC=NVDA only holds in earlyAI, 'AI convergence' is really")
print("  2022 bear-market comovement. If it holds in BOTH, robust.")
print("="*80)
print(f"\n  {'Pair':10s}  {'Sub-era':8s}  {'nu_BTC':>7}  {'nu_X':>7}  {'gap':>6}  {'LR':>8}  {'p':>8}  verdict")
print("  " + "-"*75)

for other in ['NVDA', 'AMD', 'QQQ']:
    for sub, (s, e) in SUB_ERAS.items():
        yA = get_y_range('BTC', s, e); yB = get_y_range(other, s, e)
        rA = fits[('BTC', sub)]; rB = fits[(other, sub)]
        lr, p, nu_sh = lr_test(rA, rB, yA, yB)
        gap = abs(rA.x[4] - rB.x[4])
        verdict = 'same class' if p >= 0.05 else 'DIFFERENT'
        print(f"  BTC-{other:5s}  {sub:8s}  {rA.x[4]:7.4f}  {rB.x[4]:7.4f}  {gap:6.4f}  "
              f"{lr:8.3f}  {p:8.4f}  {verdict}", flush=True)
    print()

# ═══════════════════════════════════════════════════════════════════════════
# D — ROLLING NU GAP + PATH CORRELATION
# ═══════════════════════════════════════════════════════════════════════════
print("="*80)
print("SECTION D — Rolling-nu gap paths + nu co-movement per era")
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

# Align on common dates and build gap series
def nu_series(sym):
    pts = rolling_nu[sym]
    return pd.Series([nu for _, nu in pts], index=[d for d, _ in pts])

s_btc = nu_series('BTC'); s_nvda = nu_series('NVDA')
s_amd = nu_series('AMD'); s_qqq = nu_series('QQQ')
common = s_btc.index.intersection(s_nvda.index).intersection(s_qqq.index).intersection(s_amd.index)
gap_nvda = (s_btc[common] - s_nvda[common]).abs()
gap_amd  = (s_btc[common] - s_amd[common]).abs()
gap_qqq  = (s_btc[common] - s_qqq[common]).abs()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
for sym, s in [('BTC', s_btc), ('NVDA', s_nvda), ('AMD', s_amd), ('QQQ', s_qqq)]:
    ax1.plot(s.index, s.values, label=sym, color=COLORS[sym], linewidth=1.6)
ax1.axvline(pd.Timestamp('2022-01-01'), color='gray', ls='--', lw=1)
ax1.axvline(pd.Timestamp('2023-04-01'), color='red', ls=':', lw=1.5, label='NVDA break (2023-04)')
ax1.set_ylabel('nu (dof)'); ax1.invert_yaxis()
ax1.set_title('Rolling GAS-t nu (1-yr window) — smaller = heavier tail')
ax1.legend(ncol=3, fontsize=9)

ax2.plot(common, gap_nvda.values, label='|BTC - NVDA|', color=COLORS['NVDA'], lw=1.8)
ax2.plot(common, gap_amd.values,  label='|BTC - AMD|',  color=COLORS['AMD'],  lw=1.4, alpha=0.7)
ax2.plot(common, gap_qqq.values,  label='|BTC - QQQ|',  color=COLORS['QQQ'],  lw=1.8)
ax2.axvline(pd.Timestamp('2022-01-01'), color='gray', ls='--', lw=1, label='AI era start')
ax2.axvline(pd.Timestamp('2023-04-01'), color='red', ls=':', lw=1.5)
ax2.set_ylabel('|nu gap|'); ax2.set_xlabel('Date')
ax2.set_title('Tail-class distance from BTC')
ax2.legend(ncol=2, fontsize=9)
plt.tight_layout()
plt.savefig('figures/rolling_nu_gap.png', dpi=150); plt.close()
print("  Saved figures/rolling_nu_gap.png", flush=True)

# Era-mean gaps + path correlations
era_break = pd.Timestamp('2022-01-01')
print(f"\n  {'Metric':32s}  {'Crypto era':>11}  {'AI era':>11}")
print("  " + "-"*60)
for name, gap in [('mean |nu gap| BTC-NVDA', gap_nvda), ('mean |nu gap| BTC-AMD', gap_amd),
                  ('mean |nu gap| BTC-QQQ', gap_qqq)]:
    m_cr = gap[gap.index < era_break].mean()
    m_ai = gap[gap.index >= era_break].mean()
    print(f"  {name:32s}  {m_cr:11.4f}  {m_ai:11.4f}")

print(f"\n  nu-path correlation with BTC (co-movement of tail dynamics):")
print(f"  {'Pair':12s}  {'Crypto era':>11}  {'AI era':>11}")
print("  " + "-"*40)
for name, s in [('BTC-NVDA', s_nvda), ('BTC-AMD', s_amd), ('BTC-QQQ', s_qqq)]:
    cr_mask = common < era_break; ai_mask = common >= era_break
    c_cr = np.corrcoef(s_btc[common][cr_mask], s[common][cr_mask])[0,1] if cr_mask.sum() > 3 else np.nan
    c_ai = np.corrcoef(s_btc[common][ai_mask], s[common][ai_mask])[0,1] if ai_mask.sum() > 3 else np.nan
    print(f"  {name:12s}  {c_cr:11.4f}  {c_ai:11.4f}")

print("\nALL DONE. Output: narrative_tests_output.txt | Figure: figures/rolling_nu_gap.png")
log.close()
