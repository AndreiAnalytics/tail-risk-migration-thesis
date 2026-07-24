"""
daily_prehistory_test.py — Was NVDA in the index's tail class BEFORE crypto?

The hourly sample starts in 2018, so the thesis cannot show at hourly frequency
that NVDA's tail abnormality was acquired rather than innate. Daily data can:
all comparisons here are within-frequency (daily vs daily), so the frequency
level of nu is irrelevant; only the cross-sectional ordering matters.

Windows (daily):
  pre-crypto   2005-2016  (GPU mining immaterial for NVDA revenue)
  pre-crypto2  2010-2016  (post-GFC robustness window)
  mining era   2017-2021  (mining material; SEC disclosure period)
  AI era       2022-2025

Prediction of the acquisition story: NVDA ~ QQQ pre-crypto, NVDA != QQQ
(heavier) from the mining era onward.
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

log = open('daily_prehistory_output.txt', 'w', encoding='utf-8')
sys.stdout = Tee(sys.__stdout__, log)

WINDOWS = {
    'pre-crypto 2005-16': ('2005-01-01', '2016-12-31'),
    'pre-crypto 2010-16': ('2010-01-01', '2016-12-31'),
    'mining era 2017-21': ('2017-01-01', '2021-12-31'),
    'AI era 2022-25':     ('2022-01-01', '2025-12-31'),
}

print("Loading daily data...", flush=True)
d = pd.read_csv(r'C:\Users\andre\Documents\Bachelor_Thesis\Data\daily_prehistory.csv')
d['Date'] = pd.to_datetime(d['Date'])
d = d.sort_values(['Symbol', 'Date'])
d['LR'] = d.groupby('Symbol')['Close'].transform(lambda x: np.log(x / x.shift(1)))
d = d.dropna(subset=['LR'])

def get_y(sym, w):
    s, e = WINDOWS[w]
    m = (d['Symbol'] == sym) & (d['Date'] >= s) & (d['Date'] <= e)
    return d.loc[m, 'LR'].values * 100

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
                for n0 in [2.5, 3.5, 5.0, 8.0, 15.0, 25.0]:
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

def nu_se(res, y):
    """Wald SE for nu via numerical Hessian (5x5, invert, take nu diag)."""
    x = res.x; n = len(x); eps = 1e-4
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            pp=x.copy(); pp[i]+=eps; pp[j]+=eps
            pm=x.copy(); pm[i]+=eps; pm[j]-=eps
            mp=x.copy(); mp[i]-=eps; mp[j]+=eps
            mm=x.copy(); mm[i]-=eps; mm[j]-=eps
            H[i,j] = (neg_loglik_mu(pp,y)-neg_loglik_mu(pm,y)
                      -neg_loglik_mu(mp,y)+neg_loglik_mu(mm,y))/(4*eps**2)
            H[j,i] = H[i,j]
    try:
        cov = np.linalg.inv(H)
        return float(np.sqrt(max(cov[4,4], 0)))
    except Exception:
        return np.nan

print("Warming up JIT...", flush=True)
_gas_filter_jit(0.0, 0.01, 0.95, 0.05, 4.0, np.random.randn(100))

SYMS = ['NVDA', 'AMD', 'QQQ', 'BTC']
fits = {}
print("\nGAS-t(mu) on DAILY returns — nu is only comparable within this table")
print(f"{'Window':20s}  {'Asset':5s}  {'T':>5}  {'nu':>8}  {'SE':>7}")
print('-'*55)
for w in WINDOWS:
    for sym in SYMS:
        y = get_y(sym, w)
        if len(y) < 400:
            continue
        t0 = time.time()
        res = fit_gas_mu(y)
        fits[(sym, w)] = res
        se = nu_se(res, y)
        print(f"{w:20s}  {sym:5s}  {len(y):5d}  {res.x[4]:8.4f}  {se:7.4f}  ({time.time()-t0:.0f}s)",
              flush=True)

print("\nLR tests of H0: nu_A = nu_B (within window, daily frequency)")
print(f"{'Window':20s}  {'Pair':11s}  {'nu_A':>7}  {'nu_B':>7}  {'LR':>8}  {'p':>8}  verdict")
print('-'*75)
PAIRS = [('NVDA','QQQ'), ('AMD','QQQ'), ('NVDA','AMD'), ('NVDA','BTC'), ('QQQ','BTC')]
for w in WINDOWS:
    for sA, sB in PAIRS:
        if (sA, w) not in fits or (sB, w) not in fits: continue
        yA, yB = get_y(sA, w), get_y(sB, w)
        lr, p = lr_test(fits[(sA, w)], fits[(sB, w)], yA, yB)
        v = 'same class' if p >= 0.05 else 'DIFFERENT'
        print(f"{w:20s}  {sA}-{sB:5s}  {fits[(sA,w)].x[4]:7.3f}  {fits[(sB,w)].x[4]:7.3f}  "
              f"{lr:8.3f}  {p:8.4f}  {v}", flush=True)
    print()

print("READING: acquisition story predicts NVDA~QQQ pre-crypto, NVDA<QQQ (heavier,")
print("rejected) from the mining era onward.")
print("ALL DONE. Output: daily_prehistory_output.txt")
log.close()
