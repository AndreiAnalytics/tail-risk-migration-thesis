"""
profile_ci.py — Profile-likelihood confidence intervals for nu, all 8 cells.

Wald intervals are suspect near the nu = 2 boundary. The profile CI inverts
the LR test instead: for a grid of fixed nu values, re-maximise over
(mu, omega, beta, alpha) and find where 2*[LL(nu_hat) - LL_profile(nu)]
crosses chi2_{1,0.95} = 3.841. Asymmetric intervals are expected and fine.
"""
import sys, time
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize, brentq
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

log = open('profile_ci_output.txt', 'w', encoding='utf-8')
sys.stdout = Tee(sys.__stdout__, log)

ASSETS = ['BTC', 'NVDA', 'AMD', 'QQQ']
ERA_DATES = {'Crypto': ('2018-01-01', '2021-12-31'), 'AI': ('2022-01-01', '2025-12-31')}
ERAS = ['Crypto', 'AI']
NU_CONFIRMED = {
    ('BTC', 'Crypto'): 2.1465, ('BTC', 'AI'): 2.2644,
    ('NVDA', 'Crypto'): 2.3450, ('NVDA', 'AI'): 2.2988,
    ('AMD', 'Crypto'): 2.1007, ('AMD', 'AI'): 2.1347,
    ('QQQ', 'Crypto'): 2.6157, ('QQQ', 'AI'): 2.5577,
}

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

def neg_ll_fixed_nu(p4, nu, y):
    return neg_loglik_mu([p4[0], p4[1], p4[2], p4[3], nu], y)

def profile_ll(nu, x_warm, y):
    """Max LL over (mu,om,beta,alpha) at fixed nu, warm-started."""
    r = minimize(neg_ll_fixed_nu, x_warm, args=(nu, y), method='Nelder-Mead',
                 options={'maxiter': 30000, 'xatol': 1e-8, 'fatol': 1e-8})
    return -r.fun, list(r.x)

print("Warming up JIT...", flush=True)
_gas_filter_jit(0.0, 0.01, 0.95, 0.05, 4.0, np.random.randn(100))
CRIT = stats.chi2.ppf(0.95, 1)   # 3.8415

print("\nProfile-likelihood 95% CIs for nu (LR inversion, chi2(1) 0.95 = 3.841)")
print(f"{'Cell':14s}  {'nu_hat':>7}  {'Wald-style check':>16}  {'profile 95% CI':>20}  asym")
print('-'*75)

for sym in ASSETS:
    for era in ERAS:
        t0 = time.time()
        y = get_y(sym, era)
        res = fit_gas_mu(y)
        nu_hat = res.x[4]; ll_max = -res.fun
        conf = NU_CONFIRMED[(sym, era)]
        if abs(nu_hat - conf) > 0.02:
            print(f"{sym} {era}: WARNING fit mismatch {nu_hat:.4f} vs {conf:.4f}")
        x4 = [res.x[0], res.x[1], res.x[2], res.x[3]]

        def dev(nu, warm=x4):
            ll, _ = profile_ll(nu, warm, y)
            return 2*(ll_max - ll) - CRIT

        # Bracket then root-find each side, stepping outward with warm starts
        def find_bound(direction):
            step = 0.02; nu_prev = nu_hat; warm = list(x4)
            d_prev = -CRIT   # dev at nu_hat is -CRIT (2*0 - CRIT)
            for i in range(1, 60):
                nu_try = nu_hat + direction * step * i
                if nu_try <= 2.051:
                    return 2.05   # boundary-censored
                ll, warm = profile_ll(nu_try, warm, y)
                d = 2*(ll_max - ll) - CRIT
                if d > 0:
                    # root between nu_prev and nu_try
                    lo, hi = (nu_prev, nu_try) if nu_prev < nu_try else (nu_try, nu_prev)
                    return brentq(lambda n: dev(n), lo, hi, xtol=1e-4)
                nu_prev = nu_try; d_prev = d
            return np.nan

        lo_b = find_bound(-1.0)
        hi_b = find_bound(+1.0)
        asym = (hi_b - nu_hat) / max(nu_hat - lo_b, 1e-9)
        cens = ' (boundary)' if lo_b <= 2.0501 else ''
        print(f"{sym:4s} {era:8s}  {nu_hat:7.4f}  "
              f"[{nu_hat-1.96*0:.0f}--]{'':>8}  "
              f"[{lo_b:7.4f},{hi_b:8.4f}]{cens}  {asym:5.2f}  ({time.time()-t0:.0f}s)", flush=True)

print("\nasym = (upper-nu_hat)/(nu_hat-lower); 1.00 would be symmetric (Wald-like).")
print("ALL DONE. Output: profile_ci_output.txt")
log.close()
