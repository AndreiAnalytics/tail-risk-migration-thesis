"""
deseasonalized_test.py — Does the tail-class taxonomy survive removal of
intraday diurnal seasonality?

Each hourly return is standardised by the standard deviation of returns in the
same hour-of-day bucket (per asset, per era) — the standard treatment for the
deterministic intraday volatility pattern (Andersen-Bollerslev style). GAS-t
is then refitted on the deseasonalised series and the key LR tests re-run.
nu is scale-invariant, so this changes results only through the REMOVAL of the
periodic variance mixture that autoregressive filters cannot absorb.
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

log = open('deseasonalized_v2_output.txt', 'w', encoding='utf-8')
sys.stdout = Tee(sys.__stdout__, log)

ERA_DATES = {'Crypto': ('2018-01-01', '2021-12-31'), 'AI': ('2022-01-01', '2025-12-31')}
ERAS = ['Crypto', 'AI']

print("Loading data...", flush=True)
raw = pd.read_csv(r'C:\Users\andre\Documents\Bachelor_Thesis\Data\Unified_Market_Data_BTC_2018_2025.csv')
raw['DateTime'] = pd.to_datetime(raw['DateTime'])
raw = raw.sort_values(['Symbol', 'DateTime']).reset_index(drop=True)
raw['LR'] = raw.groupby('Symbol')['VWAP'].transform(lambda x: np.log(x / x.shift(1)))
df = raw.dropna(subset=['LR']).copy()
df['hour'] = df['DateTime'].dt.hour

df['year'] = df['DateTime'].dt.year

def get_y_deseason(sym, era):
    s, e = ERA_DATES[era]
    sub = df[(df['Symbol'] == sym) & (df['DateTime'] >= s) & (df['DateTime'] <= e)].copy()
    y = sub['LR'].values * 100
    # per-YEAR x per-hour std: era-pooled factors mix quiet and manic years,
    # which produced degenerate Crypto-era fits in v1
    hstd = sub.groupby(['year', 'hour'])['LR'].transform('std').values * 100
    hstd = np.where(hstd > 1e-8, hstd, np.nan)
    out = y / hstd
    return out[~np.isnan(out)]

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
    """Two-stage: coarse pass (3k iters) over the full 240-start grid, then a
    full polish (50k iters) of the 5 best coarse solutions. Same optimum as the
    single-stage grid on raw data, at a fraction of the runtime on surfaces
    where many starts fail to converge quickly."""
    v0 = max(np.var(y), 1e-8); lv0 = np.log(v0)
    y_mean = float(np.mean(y))
    coarse = []
    for mu0 in [0.0, y_mean]:
        for b0 in [0.70, 0.85, 0.92, 0.96, 0.99]:
            for a0 in [0.02, 0.05, 0.10, 0.20]:
                if a0 + b0 >= 0.9999: continue
                om0 = (1 - b0) * lv0
                for n0 in [2.1, 2.5, 3.5, 5.0, 8.0, 15.0]:
                    try:
                        res = minimize(neg_loglik_mu, [mu0, om0, b0, a0, n0],
                                       args=(y,), method='Nelder-Mead',
                                       options={'maxiter': 3000, 'xatol': 1e-6, 'fatol': 1e-6})
                        coarse.append(res)
                    except Exception:
                        pass
    coarse.sort(key=lambda r: r.fun)
    best_val = np.inf; best_res = None
    for r0 in coarse[:5]:
        try:
            res = minimize(neg_loglik_mu, r0.x, args=(y,), method='Nelder-Mead',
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

FULLGRID_NU = {
    ('BTC', 'Crypto'): 2.1465, ('BTC', 'AI'): 2.2644,
    ('NVDA', 'Crypto'): 2.3450, ('NVDA', 'AI'): 2.2988,
    ('AMD', 'Crypto'): 2.1007, ('AMD', 'AI'): 2.1347,
    ('QQQ', 'Crypto'): 2.6157, ('QQQ', 'AI'): 2.5577,
}

# Validate two-stage fitter against a known raw-data optimum first
def get_y_raw(sym, era):
    s, e = ERA_DATES[era]
    m = (df['Symbol'] == sym) & (df['DateTime'] >= s) & (df['DateTime'] <= e)
    return df.loc[m, 'LR'].values * 100

t0 = time.time()
_val = fit_gas_mu(get_y_raw('BTC', 'AI'))
print(f"Fitter validation: BTC AI raw nu={_val.x[4]:.4f} (expect 2.2644)  "
      f"[{time.time()-t0:.0f}s]  {'OK' if abs(_val.x[4]-2.2644)<0.01 else '*** FAIL'}",
      flush=True)

print("\nGAS-t(mu) on DESEASONALISED hourly returns (hour-of-day std removed)")
print(f"{'Cell':14s}  {'nu_deseas':>9}  {'nu_raw':>8}  {'shift':>7}")
print('-'*45)
fits = {}
for sym in ['BTC', 'NVDA', 'AMD', 'QQQ']:
    for era in ERAS:
        t0 = time.time()
        y = get_y_deseason(sym, era)
        res = fit_gas_mu(y)
        fits[(sym, era)] = res
        nu = res.x[4]; rawv = FULLGRID_NU[(sym, era)]
        print(f"{sym:4s} {era:8s}  {nu:9.4f}  {rawv:8.4f}  {nu-rawv:+7.4f}  ({time.time()-t0:.0f}s)",
              flush=True)

print("\nKEY LR TESTS on deseasonalised returns:")
print(f"{'Pair':10s}  {'Era':8s}  {'LR':>8}  {'p':>8}  verdict")
print('-'*48)
for sA, sB in [('BTC','NVDA'), ('BTC','AMD'), ('BTC','QQQ'), ('NVDA','QQQ')]:
    for era in ERAS:
        yA, yB = get_y_deseason(sA, era), get_y_deseason(sB, era)
        lr, p = lr_test(fits[(sA, era)], fits[(sB, era)], yA, yB)
        v = 'same class' if p >= 0.05 else 'DIFFERENT'
        print(f"{sA}-{sB:5s}  {era:8s}  {lr:8.3f}  {p:8.4f}  {v}", flush=True)
    print()

print("VERDICT: if BTC-NVDA is DIFFERENT (Crypto) and same (AI) here, the")
print("taxonomy is robust to diurnal seasonality and the headline stands.")
print("ALL DONE. Output: deseasonalized_output.txt")
log.close()
