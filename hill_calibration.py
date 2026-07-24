"""
hill_calibration.py — Is each asset's observed Hill index consistent with its
fitted t(nu) innovation distribution?

Parametric bootstrap: for each (asset, era), simulate B samples of size T from
the fitted t(nu) (standardised to unit variance, as GARCH z_t is), compute the
Hill index on the left tail with the SAME k rule, and locate the observed Hill
value in that null distribution.

  - If observed Hill sits inside the simulated band  -> extreme tail IS
    consistent with the fitted nu (Hill 'rejection' was just finite-k bias).
  - If observed Hill sits above the band -> the asset's extreme tail is
    LIGHTER than t(nu): the fitted nu is a bulk-shape parameter, not an
    extreme-tail parameter, for that asset.
"""
import sys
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

log = open('hill_calibration_output.txt', 'w', encoding='utf-8')
sys.stdout = Tee(sys.__stdout__, log)

ERA_DATES = {'Crypto': ('2018-01-01', '2021-12-31'), 'AI': ('2022-01-01', '2025-12-31')}
ERAS = ['Crypto', 'AI']

print("Loading data...", flush=True)
raw = pd.read_csv(r'C:\Users\andre\Documents\Bachelor_Thesis\Data\Unified_Market_Data_BTC_2018_2025.csv')
raw['DateTime'] = pd.to_datetime(raw['DateTime'])
raw = raw.sort_values(['Symbol', 'DateTime']).reset_index(drop=True)
raw['Log_Return'] = raw.groupby('Symbol')['VWAP'].transform(lambda x: np.log(x / x.shift(1)))
df = raw.dropna(subset=['Log_Return']).copy()

def get_y(sym, era):
    s, e = ERA_DATES[era]
    mask = (df['Symbol'] == sym) & (df['DateTime'] >= s) & (df['DateTime'] <= e)
    return df.loc[mask, 'Log_Return'].values * 100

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

_garch_filter_jit(0.0, 0.01, 0.9, 0.05, np.random.randn(100).astype(np.float64))

def hill_alpha(losses, k_frac=0.05):
    x = np.sort(losses[losses > 0])[::-1]
    k = max(int(len(x) * k_frac), 10)
    xk = x[k]
    if xk <= 0: return np.nan
    return 1.0 / np.mean(np.log(x[:k] / xk))

B = 2000
rng = np.random.default_rng(123)

print("\n" + "="*88)
print("HILL CALIBRATION: observed Hill(z) vs parametric-bootstrap band under fitted t(nu)")
print(f"  B={B} simulations per cell; simulated samples standardised like z_t")
print("="*88)
print(f"\n  {'Cell':14s}  {'nu_fit':>7}  {'Hill_obs':>9}  {'sim mean':>9}  {'sim 95% band':>18}  {'p':>7}  verdict")
print("  " + "-"*86)

results = {}
for sym in ['BTC', 'NVDA', 'AMD', 'QQQ']:
    for era in ERAS:
        y = get_y(sym, era)
        res = minimize(garch_negll, GARCH_WARM[(sym, era)], args=(y,),
                       method='Nelder-Mead',
                       options={'maxiter': 20000, 'xatol': 1e-8, 'fatol': 1e-8})
        mu, om, b, a, nu = res.x
        s2 = _garch_filter_jit(mu, om, b, a, y)
        z = (y - mu) / np.sqrt(s2)
        T = len(z)
        obs = hill_alpha(-z[z < 0])

        # Simulate: t(nu) scaled to unit variance (like standardised residuals)
        scale = np.sqrt((nu - 2) / nu)
        sims = np.empty(B)
        for i in range(B):
            zs = stats.t.rvs(df=nu, size=T, random_state=rng) * scale
            sims[i] = hill_alpha(-zs[zs < 0])
        lo, hi = np.nanpercentile(sims, [2.5, 97.5])
        # two-sided p: where does obs fall in sim distribution
        p = 2 * min(np.mean(sims <= obs), np.mean(sims >= obs))
        p = min(p, 1.0)
        if obs > hi:   verdict = 'LIGHTER than t(nu)'
        elif obs < lo: verdict = 'HEAVIER than t(nu)'
        else:          verdict = 'consistent with t(nu)'
        results[(sym, era)] = dict(nu=nu, obs=obs, lo=lo, hi=hi, p=p)
        print(f"  {sym:4s} {era:8s}  {nu:7.4f}  {obs:9.4f}  {np.mean(sims):9.4f}  "
              f"[{lo:7.4f},{hi:8.4f}]  {p:7.4f}  {verdict}", flush=True)

print("""
  READING GUIDE:
  'consistent'  -> fitted nu genuinely describes that asset's extreme tail.
  'LIGHTER'     -> nu is a bulk-shape parameter for this asset; its extreme
                   tail decays faster than t(nu). Reactive volatility (high
                   GARCH alpha) absorbs extremes into sigma_t.
  If BTC is consistent but NVDA is LIGHTER, the 'same tail class' claim needs
  qualifying: same conditional-density shape, different extreme-tail exponent.
""")
log.close()
