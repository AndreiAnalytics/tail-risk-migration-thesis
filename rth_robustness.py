"""
rth_robustness.py — Does the hourly tail-class equivalence survive when
extended-hours bars are excluded?

The unified hourly data spans 04:00-19:00 (premarket + regular + after-hours).
Thin extended-hours bars could inflate equity tail estimates. Here we keep
only bars stamped 10:00-15:00 (fully inside the regular session under
bar-start timestamps), apply the SAME filter to BTC for symmetry, refit
GAS-t(mu) with the full grid, and re-run the key LR tests.

If BTC=NVDA (AI era) survives on regular-hours bars, the illiquidity
objection is dead. If not, the equivalence is an extended-hours artefact.
"""
import sys, time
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

log = open('rth_robustness_output.txt', 'w', encoding='utf-8')
sys.stdout = Tee(sys.__stdout__, log)

ERA_DATES = {'Crypto': ('2018-01-01', '2021-12-31'), 'AI': ('2022-01-01', '2025-12-31')}
ERAS = ['Crypto', 'AI']
RTH_HOURS = set(range(10, 16))   # bars 10:00..15:00 — fully inside 09:30-16:00

print("Loading data...", flush=True)
raw = pd.read_csv(r'C:\Users\andre\Documents\Bachelor_Thesis\Data\Unified_Market_Data_BTC_2018_2025.csv')
raw['DateTime'] = pd.to_datetime(raw['DateTime'])
raw = raw.sort_values(['Symbol', 'DateTime']).reset_index(drop=True)
# IMPORTANT: compute returns on the ORIGINAL hourly grid first, THEN keep only
# returns whose full 1-hour span lies inside regular trading hours. A return
# stamped at bar h covers (h-1, h), so keeping bars stamped 11:00-15:00 keeps
# pure 1-hour returns spanning 10:00-15:00 — no overnight or extended-hours
# span ever enters. (Filtering bars before differencing would create 19-hour
# close-to-open gap returns and mechanically crush nu toward the boundary.)
raw['Log_Return'] = raw.groupby('Symbol')['VWAP'].transform(lambda x: np.log(x / x.shift(1)))
raw = raw[raw['DateTime'].dt.hour.isin(set(range(11, 16)))].copy()
df = raw.dropna(subset=['Log_Return']).copy()
print(f"RTH-only 1-hour returns: {len(df):,}", flush=True)

def get_y(sym, era):
    s, e = ERA_DATES[era]
    m = (df['Symbol'] == sym) & (df['DateTime'] >= s) & (df['DateTime'] <= e)
    return df.loc[m, 'Log_Return'].values * 100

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
    llA, llB = -resA.fun, -resB.fun
    pA, pB = resA.x, resB.x
    init = [pA[0],pA[1],pA[2],pA[3], pB[0],pB[1],pB[2],pB[3], (pA[4]+pB[4])/2]
    r = minimize(gas_mu_restricted_nll, init, args=(yA, yB), method='Nelder-Mead',
                 options={'maxiter': 50000, 'xatol': 1e-7, 'fatol': 1e-7})
    lr = max(2*(llA + llB + r.fun), 0.0)
    return lr, 1 - stats.chi2.cdf(lr, df=1)

print("Warming up JIT...", flush=True)
_gas_filter_jit(0.0, 0.01, 0.95, 0.05, 4.0, np.random.randn(100))

FULLGRID_NU = {   # from the full 04:00-19:00 grid, for comparison
    ('BTC', 'Crypto'): 2.1465, ('BTC', 'AI'): 2.2644,
    ('NVDA', 'Crypto'): 2.3450, ('NVDA', 'AI'): 2.2988,
    ('AMD', 'Crypto'): 2.1007, ('AMD', 'AI'): 2.1347,
    ('QQQ', 'Crypto'): 2.6157, ('QQQ', 'AI'): 2.5577,
}

print("\nGAS-t(mu) on REGULAR-HOURS bars only (10:00-15:00)")
print(f"{'Cell':14s}  {'T':>6}  {'nu_RTH':>8}  {'nu_full':>8}  {'shift':>7}")
print('-'*52)
fits = {}
for sym in ['BTC', 'NVDA', 'AMD', 'QQQ']:
    for era in ERAS:
        t0 = time.time()
        y = get_y(sym, era)
        res = fit_gas_mu(y)
        fits[(sym, era)] = res
        nu = res.x[4]; full = FULLGRID_NU[(sym, era)]
        print(f"{sym:4s} {era:8s}  {len(y):6d}  {nu:8.4f}  {full:8.4f}  {nu-full:+7.4f}  ({time.time()-t0:.0f}s)",
              flush=True)

print("\nKEY LR TESTS on RTH-only bars:")
print(f"{'Pair':10s}  {'Era':8s}  {'LR':>8}  {'p':>8}  verdict")
print('-'*48)
for sA, sB in [('BTC','NVDA'), ('BTC','AMD'), ('BTC','QQQ'), ('NVDA','QQQ')]:
    for era in ERAS:
        yA, yB = get_y(sA, era), get_y(sB, era)
        lr, p = lr_test(fits[(sA, era)], fits[(sB, era)], yA, yB)
        v = 'same class' if p >= 0.05 else 'DIFFERENT'
        print(f"{sA}-{sB:5s}  {era:8s}  {lr:8.3f}  {p:8.4f}  {v}", flush=True)
    print()

print("VERDICT GUIDE: if BTC-NVDA (AI) is still 'same class' and BTC-NVDA (Crypto)")
print("still 'DIFFERENT', the convergence is not an extended-hours artefact.")
print("ALL DONE. Output: rth_robustness_output.txt")
log.close()
