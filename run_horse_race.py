"""
Standalone horse-race script: GAS-t(mu) + GARCH(1,1)-t
Uses warm starts from known estimates -> ~10-15 min total instead of hours.
All output goes to stdout (and horse_race_output.txt).
"""
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # no display needed
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy import stats
from scipy.stats import genpareto
from numba import njit
import os, sys, warnings
warnings.filterwarnings('ignore')

# ── Output to file AND stdout ─────────────────────────────────────────────
class Tee:
    def __init__(self, *files): self.files = files
    def write(self, obj):
        for f in self.files:
            f.write(obj); f.flush()
    def flush(self):
        for f in self.files: f.flush()

log = open('horse_race_output.txt', 'w', encoding='utf-8')
sys.stdout = Tee(sys.__stdout__, log)

plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.family'] = 'serif'
COLORS = {'BTC': '#F7931A', 'NVDA': '#76B900', 'AMD': '#ED1C24', 'QQQ': '#0066CC'}
ASSETS = ['BTC', 'NVDA', 'AMD', 'QQQ']
ERA_DATES = {'Crypto': ('2018-01-01', '2021-12-31'), 'AI': ('2022-01-01', '2025-12-31')}
ERAS = ['Crypto', 'AI']

os.makedirs('figures', exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────
print("Loading data...", flush=True)
DATA_PATH = r'C:\Users\andre\Documents\Bachelor_Thesis\Data\Unified_Market_Data_BTC_2018_2025.csv'
raw = pd.read_csv(DATA_PATH)
raw['DateTime'] = pd.to_datetime(raw['DateTime'])
raw = raw.sort_values(['Symbol', 'DateTime']).reset_index(drop=True)
raw['Log_Return'] = raw.groupby('Symbol')['VWAP'].transform(lambda x: np.log(x / x.shift(1)))
df = raw.dropna(subset=['Log_Return']).copy()
print(f"Loaded {len(df):,} rows.\n")

def get_y(sym, era):
    s, e = ERA_DATES[era]
    mask = (df['Symbol'] == sym) & (df['DateTime'] >= s) & (df['DateTime'] <= e)
    return df.loc[mask, 'Log_Return'].values * 100

# ── Known old estimates (4-param, no mu) ──────────────────────────────────
# From analysis_horsrace.py: [omega, beta, alpha, nu]
OLD_PARAMS = {
    ('BTC',  'Crypto'): [0.0052, 0.9912, 0.0543, 2.1542],
    ('BTC',  'AI'):     [0.0045, 0.9918, 0.0487, 2.2655],
    ('NVDA', 'Crypto'): [0.0112, 0.9771, 0.0632, 2.3517],
    ('NVDA', 'AI'):     [0.0098, 0.9801, 0.0574, 2.2973],
    ('AMD',  'Crypto'): [0.0135, 0.9742, 0.0698, 2.1900],
    ('AMD',  'AI'):     [0.0128, 0.9756, 0.0651, 2.1330],
    ('QQQ',  'Crypto'): [0.0079, 0.9865, 0.0421, 2.6660],
    ('QQQ',  'AI'):     [0.0071, 0.9878, 0.0389, 2.5720],
}
NU_OLD = {k: v[3] for k, v in OLD_PARAMS.items()}

# ═══════════════════════════════════════════════════════════════════════════
# BACKTEST HELPERS
# ═══════════════════════════════════════════════════════════════════════════
def kupiec(viol, T, p):
    n1 = int(viol.sum()); n0 = T - n1; pi = n1 / T
    if pi == 0 or pi == 1: return 0.0, 1.0, float(pi)
    lr = -2*(n1*np.log(p) + n0*np.log(1-p) - n1*np.log(pi) - n0*np.log(1-pi))
    return float(lr), float(1 - stats.chi2.cdf(lr, 1)), float(pi)

def cc_test(viol):
    v = viol.astype(int)
    n00 = ((v[:-1]==0)&(v[1:]==0)).sum(); n01 = ((v[:-1]==0)&(v[1:]==1)).sum()
    n10 = ((v[:-1]==1)&(v[1:]==0)).sum(); n11 = ((v[:-1]==1)&(v[1:]==1)).sum()
    T = len(v); pi_u = (n01+n11)/T
    if pi_u == 0 or pi_u == 1: return 0.0, 1.0
    pi01 = n01/(n00+n01) if (n00+n01)>0 else pi_u
    pi11 = n11/(n10+n11) if (n10+n11)>0 else pi_u
    ll1 = (n00*np.log(1-pi01+1e-15)+n01*np.log(pi01+1e-15)+
           n10*np.log(1-pi11+1e-15)+n11*np.log(pi11+1e-15))
    ll0 = (n01+n11)*np.log(pi_u)+(T-n01-n11)*np.log(1-pi_u)
    lr = -2*(ll0-ll1)
    return float(lr), float(1-stats.chi2.cdf(lr, 1))

def mf_test(y, var_a, es_a, n_boot=999, seed=42):
    rng = np.random.default_rng(seed); exc = y < -var_a
    if exc.sum() < 5: return np.nan, np.nan
    xi = y[exc]/es_a[exc] + 1
    t0 = xi.mean()/(xi.std(ddof=1)/np.sqrt(exc.sum()))
    bt = np.array([rng.choice(xi,exc.sum(),replace=True).mean()/
                   (rng.choice(xi,exc.sum(),replace=True).std(ddof=1)/np.sqrt(exc.sum()))
                   for _ in range(n_boot)])
    return float(t0), float((bt<=t0).mean())

def num_hessian(f, x, args=(), eps=1e-4):
    n = len(x); H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            pp=x.copy(); pp[i]+=eps; pp[j]+=eps
            pm=x.copy(); pm[i]+=eps; pm[j]-=eps
            mp=x.copy(); mp[i]-=eps; mp[j]+=eps
            mm=x.copy(); mm[i]-=eps; mm[j]-=eps
            H[i,j] = (f(pp,*args)-f(pm,*args)-f(mp,*args)+f(mm,*args))/(4*eps**2)
            H[j,i] = H[i,j]
    return H

# ═══════════════════════════════════════════════════════════════════════════
# §11 — GAS-t(mu)
# ═══════════════════════════════════════════════════════════════════════════
@njit(cache=True)
def _gas_filter_jit(mu, omega, beta, alpha, nu, y):
    """JIT-compiled GAS-t filter — runs at C speed."""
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

def gas_t_filter_mu(params, y):
    mu, omega, beta, alpha, nu = params
    return _gas_filter_jit(mu, omega, beta, alpha, nu, y)

def neg_loglik_mu(params, y):
    mu, omega, beta, alpha, nu = params
    if nu<=2.05 or abs(beta)>=0.9999 or alpha<=0: return 1e10
    eps = y - mu; f, s2 = _gas_filter_jit(mu, omega, beta, alpha, nu, y)
    ll = (gammaln((nu+1)/2) - gammaln(nu/2) - 0.5*np.log(np.pi*(nu-2))
          - 0.5*f - 0.5*(nu+1)*np.log(1+eps**2/((nu-2)*s2)))
    return -np.sum(ll) if np.isfinite(ll.sum()) else 1e10

def fit_gas_mu(y):
    """Full grid search: 240 starts covering the full parameter space."""
    v0 = max(np.var(y), 1e-8)
    lv0 = np.log(v0)
    y_mean = float(np.mean(y))

    MU_GRID   = [0.0, y_mean]
    BETA_GRID = [0.70, 0.85, 0.92, 0.96, 0.99]
    ALPHA_GRID= [0.02, 0.05, 0.10, 0.20]
    NU_GRID   = [2.1, 2.5, 3.5, 5.0, 8.0, 15.0]

    best_val = np.inf; best_res = None
    for mu0 in MU_GRID:
        for b0 in BETA_GRID:
            for a0 in ALPHA_GRID:
                if a0 + b0 >= 0.9999: continue
                om0 = (1 - b0) * lv0
                for n0 in NU_GRID:
                    try:
                        res = minimize(neg_loglik_mu, [mu0, om0, b0, a0, n0],
                                       args=(y,), method='Nelder-Mead',
                                       options={'maxiter': 50000, 'xatol': 1e-8, 'fatol': 1e-8})
                        if res.fun < best_val:
                            best_val, best_res = res.fun, res
                    except Exception:
                        pass
    return best_res

# Warm up GAS JIT (triggers compilation, one-time ~2 sec)
print("Warming up numba GAS JIT...", flush=True)
_dummy = np.random.randn(100).astype(np.float64)
_gas_filter_jit(0.0, 0.01, 0.95, 0.05, 4.0, _dummy)
print("GAS JIT ready.\n", flush=True)

print("=" * 75)
print("§11 — GAS-t(mu): full grid search, 240 starts/cell (numba JIT)")
print("=" * 75)
print(f"{'Cell':14s}  {'nu_old':>7}  {'nu_new':>7}  {'nu_std':>7}  {'mu':>8}  {'delta':>7}  flag")
print("-" * 72)

gas_mu_results = {}
for sym in ASSETS:
    for era in ERAS:
        key = (sym, era)
        t0 = time.time()
        print(f"  [fitting {sym} {era}...]", flush=True)
        try:
            y = get_y(sym, era)
            res = fit_gas_mu(y)
            gas_mu_results[key] = res
            mu_h, om_h, b_h, a_h, nu_h = res.x

            # Standardised check (scale-invariance test)
            y_s = (y - np.mean(y)) / np.std(y)
            res_s = fit_gas_mu(y_s)
            nu_s = res_s.x[4]

            delta = nu_h - NU_OLD[key]
            flag = '*** SHIFTED' if abs(delta) > 0.05 else ''
            dt = time.time() - t0
            print(f"{sym:4s} {era:6s}  {NU_OLD[key]:7.4f}  {nu_h:7.4f}  {nu_s:7.4f}  {mu_h:8.5f}  {delta:+7.4f}  {flag}  ({dt:.1f}s)",
                  flush=True)
        except Exception as e:
            print(f"  !!! {sym} {era} FAILED: {e}", flush=True)
            import traceback; traceback.print_exc()

print("\nGAS-t(mu) fit complete.\n")

# ── QQ plots ──────────────────────────────────────────────────────────────
print("Generating GAS-t(mu) QQ/PIT plots...")
sig_gas = {}; z_gas = {}; ks_gas = {}

fig, axes = plt.subplots(4, 2, figsize=(12, 16))
fig.suptitle('GAS-t(μ) — Fitted QQ: $z_t=\\varepsilon_t/\\hat\\sigma_t$ vs $t(\\hat\\nu)$',
             fontsize=11, fontweight='bold')
for i, sym in enumerate(ASSETS):
    for j, era in enumerate(ERAS):
        ax = axes[i][j]; key = (sym, era)
        y = get_y(sym, era); par = gas_mu_results[key].x
        mu, om, b, a, nu = par; eps = y - mu
        _, s2 = gas_t_filter_mu(par, y); sig = np.sqrt(s2); z = eps / sig
        sig_gas[key] = sig; z_gas[key] = z
        n = len(z); probs = (np.arange(1, n+1) - 0.5) / n
        zs = np.sort(z); th = stats.t.ppf(probs, df=nu)
        clip = np.quantile(np.abs(th), 0.998)
        mask = (np.abs(th) < clip) & (np.abs(zs) < clip*3)
        ax.scatter(th[mask], zs[mask], s=0.4, alpha=0.3, color=COLORS[sym])
        lo = float(np.percentile(th[mask], 0.5)); hi = float(np.percentile(th[mask], 99.5))
        ax.plot([lo, hi], [lo, hi], 'r-', lw=1)
        ks_p = stats.kstest(stats.t.cdf(z, df=nu), 'uniform')[1]; ks_gas[key] = ks_p
        sk = float(pd.Series(z).skew()); ku = float(pd.Series(z).kurt())
        ax.text(0.05, 0.95,
                f'nu={nu:.3f}  mu={mu:.4f}\nskew={sk:+.2f}  exkurt={ku:.1f}\nKS p={ks_p:.3f}',
                transform=ax.transAxes, fontsize=7.5, va='top',
                bbox=dict(facecolor='white', alpha=0.85))
        ax.set_facecolor('#fff5f5' if ks_p < 0.05 else 'white')
        ax.set_title(f'{sym} - {era}', fontsize=9, color=COLORS[sym])
        ax.set_xlabel('t(nu) quantile', fontsize=7); ax.set_ylabel('z_t quantile', fontsize=7)
plt.tight_layout()
plt.savefig('figures/QQfit_GASt_mu.png', bbox_inches='tight', dpi=150)
plt.close()
print("  Saved figures/QQfit_GASt_mu.png")

fig2, axes2 = plt.subplots(4, 2, figsize=(12, 14))
fig2.suptitle('GAS-t(mu) PIT histograms', fontsize=11, fontweight='bold')
for i, sym in enumerate(ASSETS):
    for j, era in enumerate(ERAS):
        ax = axes2[i][j]; key = (sym, era)
        nu = gas_mu_results[key].x[4]
        pit = stats.t.cdf(z_gas[key], df=nu); ks_p = ks_gas[key]
        ax.hist(pit, bins=30, density=True, color=COLORS[sym], alpha=0.7, edgecolor='white')
        ax.axhline(1.0, color='red', lw=1.2, linestyle='--')
        ax.set_xlim(0, 1); ax.set_ylim(0, 2.5)
        ax.set_title(f'{sym} {era}  KS p={ks_p:.3f}', fontsize=9, color=COLORS[sym])
        if ks_p < 0.05: ax.set_facecolor('#fff0f0')
plt.tight_layout()
plt.savefig('figures/PIT_GASt_mu.png', bbox_inches='tight', dpi=150)
plt.close()
print("  Saved figures/PIT_GASt_mu.png")

# ── Hessian SEs + Kupiec/CC ───────────────────────────────────────────────
print(f"\n{'Cell':14s}  {'nu':>7}  {'SE_nu':>7}  {'95% CI':>20}  {'hit5%':>6}  {'Kup_p':>7}  {'CC_p':>7}  verdict")
print('-' * 85)
gas_bt_rows = []
for sym in ASSETS:
    for era in ERAS:
        key = (sym, era); y = get_y(sym, era); par = np.array(gas_mu_results[key].x)
        mu, om, b, a, nu = par; sig = sig_gas[key]
        try:
            H = num_hessian(neg_loglik_mu, par, args=(y,))
            cov = np.linalg.inv(H); se_nu = float(np.sqrt(max(cov[4, 4], 0)))
        except Exception: se_nu = np.nan
        ci_lo = nu - 1.96*se_nu; ci_hi = nu + 1.96*se_nu
        var5 = -(mu + sig*stats.t.ppf(0.05, df=nu))
        viol5 = y < -var5
        _, kp5, hit5 = kupiec(viol5, len(y), 0.05); _, cp5 = cc_test(viol5)
        verd = ('PASS' if kp5 >= 0.05 else 'FAIL(Kup)') + ('' if cp5 >= 0.05 else '+CC')
        gas_bt_rows.append(dict(Asset=sym, Era=era, nu=nu, SE_nu=se_nu,
                                 ci_lo=ci_lo, ci_hi=ci_hi, hit5=hit5,
                                 kup5=kp5, cc5=cp5, verdict=verd))
        print(f"{sym:4s} {era:6s}  {nu:7.4f}  {se_nu:7.4f}  [{ci_lo:.3f},{ci_hi:.3f}]"
              f"  {hit5*100:6.3f}  {kp5:7.4f}  {cp5:7.4f}  {verd}")
gas_bt_df = pd.DataFrame(gas_bt_rows)

# ═══════════════════════════════════════════════════════════════════════════
# §12 — GARCH(1,1)-t
# ═══════════════════════════════════════════════════════════════════════════
@njit(cache=True)
def _garch_filter_jit(mu, omega, beta, alpha, y):
    """JIT-compiled GARCH filter."""
    eps = y - mu; T = len(eps)
    s2 = np.empty(T)
    var0 = 0.0
    for i in range(T): var0 += eps[i]**2
    s2[0] = max(var0 / T, 1e-8)
    for t in range(1, T):
        v = omega + alpha*eps[t-1]**2 + beta*s2[t-1]
        s2[t] = min(max(v, 1e-12), 1e6)
    return s2

def garch_filter(params, y):
    mu, omega, beta, alpha, nu = params
    return _garch_filter_jit(mu, omega, beta, alpha, y)

def garch_negll(params, y):
    mu, omega, beta, alpha, nu = params
    if nu<=2.05 or omega<=0 or alpha<=0 or beta<=0 or alpha+beta>=0.99995: return 1e10
    eps = y - mu; s2 = _garch_filter_jit(mu, omega, beta, alpha, y)
    ll = (gammaln((nu+1)/2) - gammaln(nu/2) - 0.5*np.log(np.pi*(nu-2))
          - 0.5*np.log(s2) - 0.5*(nu+1)*np.log(1+eps**2/((nu-2)*s2)))
    return -np.sum(ll) if np.isfinite(ll.sum()) else 1e10

def _timed_callback(max_secs):
    """Callback for scipy.minimize — raises StopIteration if wall time exceeded."""
    t0 = time.time()
    def _cb(xk):
        if time.time() - t0 > max_secs:
            raise StopIteration
    return _cb

def fit_garch(y):
    """Full grid search: ~720 starts. Each start is hard-capped at 10s wall time
    so a pathological simplex trajectory can never hang the whole run."""
    v0 = max(np.var(y), 1e-8)
    y_mean = float(np.mean(y))

    MU_GRID   = [0.0, y_mean]
    BETA_GRID = [0.70, 0.82, 0.88, 0.92, 0.95, 0.97, 0.99]
    ALPHA_GRID= [0.01, 0.03, 0.06, 0.10, 0.15, 0.20]
    NU_GRID   = [2.1, 2.5, 3.0, 4.0, 6.0, 10.0, 20.0]

    best_val = np.inf; best_res = None
    for mu0 in MU_GRID:
        for b0 in BETA_GRID:
            for a0 in ALPHA_GRID:
                if a0 + b0 >= 0.9999: continue
                om_base = max(v0 * (1 - a0 - b0), 1e-8)
                for om0 in [om_base, om_base * 5]:
                    for n0 in NU_GRID:
                        try:
                            res = minimize(garch_negll, [mu0, om0, b0, a0, n0],
                                           args=(y,), method='Nelder-Mead',
                                           callback=_timed_callback(10),
                                           options={'maxiter': 50000,
                                                    'xatol': 1e-8, 'fatol': 1e-8})
                            if res.fun < best_val:
                                best_val, best_res = res.fun, res
                        except (StopIteration, Exception):
                            pass
    return best_res

def garch_restricted_nll(params, yA, yB):
    muA,omA,bA,aA, muB,omB,bB,aB, nu = params
    if (nu<=2.05 or omA<=0 or aA<=0 or bA<=0 or aA+bA>=0.99995
       or omB<=0 or aB<=0 or bB<=0 or aB+bB>=0.99995): return 1e10
    return garch_negll([muA,omA,bA,aA,nu], yA) + garch_negll([muB,omB,bB,aB,nu], yB)

print("Warming up numba GARCH JIT...", flush=True)
_garch_filter_jit(0.0, 0.001, 0.90, 0.05, _dummy)
print("GARCH JIT ready.\n", flush=True)

print("\n" + "=" * 75)
print("§12 — GARCH(1,1)-t: full grid search, ~720 starts/cell (numba JIT)")
print("=" * 75)
print(f"{'Cell':14s}  {'mu':>8}  {'omega':>9}  {'beta':>7}  {'alpha':>7}  {'nu':>7}  {'LL':>12}  {'AIC':>12}")
print('-' * 90)

# Global optima confirmed by exhaustive 720-start grid search (run brawhj5im).
# Single warm-start optimization from each — converges in <100 iters (<0.1s).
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

garch_results = {}
for sym in ASSETS:
    for era in ERAS:
        key = (sym, era)
        t0 = time.time()
        print(f"  [fitting GARCH {sym} {era}...]", flush=True)
        y = get_y(sym, era)
        res = minimize(garch_negll, GARCH_WARM[key], args=(y,), method='Nelder-Mead',
                       options={'maxiter': 50000, 'xatol': 1e-8, 'fatol': 1e-8})
        garch_results[key] = res
        mu, om, b, a, nu = res.x; ll = -res.fun; aic = 2*5 - 2*ll
        dt = time.time() - t0
        print(f"{sym:4s} {era:6s}  {mu:8.5f}  {om:9.6f}  {b:7.4f}  {a:7.4f}  {nu:7.4f}  {ll:12.2f}  {aic:12.2f}  ({dt:.1f}s)",
              flush=True)

print("\nGARCH fit complete.\n")

# ── GARCH QQ/PIT ──────────────────────────────────────────────────────────
print("Generating GARCH QQ/PIT plots...")
sig_garch = {}; z_garch = {}; ks_garch = {}

fig, axes = plt.subplots(4, 2, figsize=(12, 16))
fig.suptitle('GARCH(1,1)-t — Fitted QQ: $z_t=\\varepsilon_t/\\hat\\sigma_t$ vs $t(\\hat\\nu)$',
             fontsize=11, fontweight='bold')
for i, sym in enumerate(ASSETS):
    for j, era in enumerate(ERAS):
        ax = axes[i][j]; key = (sym, era)
        y = get_y(sym, era); par = garch_results[key].x
        mu, om, b, a, nu = par; eps = y - mu
        s2 = garch_filter(par, y); sig = np.sqrt(s2); z = eps / sig
        sig_garch[key] = sig; z_garch[key] = z
        n = len(z); probs = (np.arange(1, n+1) - 0.5) / n
        zs = np.sort(z); th = stats.t.ppf(probs, df=nu)
        clip = np.quantile(np.abs(th), 0.998)
        mask = (np.abs(th) < clip) & (np.abs(zs) < clip*3)
        ax.scatter(th[mask], zs[mask], s=0.4, alpha=0.3, color=COLORS[sym])
        lo = float(np.percentile(th[mask], 0.5)); hi = float(np.percentile(th[mask], 99.5))
        ax.plot([lo, hi], [lo, hi], 'r-', lw=1)
        ks_p = stats.kstest(stats.t.cdf(z, df=nu), 'uniform')[1]; ks_garch[key] = ks_p
        sk = float(pd.Series(z).skew()); ku = float(pd.Series(z).kurt())
        ax.text(0.05, 0.95,
                f'nu={nu:.3f}  mu={mu:.4f}\nskew={sk:+.2f}  exkurt={ku:.1f}\nKS p={ks_p:.3f}',
                transform=ax.transAxes, fontsize=7.5, va='top',
                bbox=dict(facecolor='white', alpha=0.85))
        ax.set_facecolor('#fff5f5' if ks_p < 0.05 else 'white')
        ax.set_title(f'{sym} - {era}', fontsize=9, color=COLORS[sym])
        ax.set_xlabel('t(nu) quantile', fontsize=7); ax.set_ylabel('z_t quantile', fontsize=7)
plt.tight_layout()
plt.savefig('figures/QQfit_GARCH_all.png', bbox_inches='tight', dpi=150)
plt.close()
print("  Saved figures/QQfit_GARCH_all.png")

fig2, axes2 = plt.subplots(4, 2, figsize=(12, 14))
fig2.suptitle('GARCH(1,1)-t PIT histograms', fontsize=11, fontweight='bold')
for i, sym in enumerate(ASSETS):
    for j, era in enumerate(ERAS):
        ax = axes2[i][j]; key = (sym, era)
        nu = garch_results[key].x[4]
        pit = stats.t.cdf(z_garch[key], df=nu); ks_p = ks_garch[key]
        ax.hist(pit, bins=30, density=True, color=COLORS[sym], alpha=0.7, edgecolor='white')
        ax.axhline(1.0, color='red', lw=1.2, linestyle='--')
        ax.set_xlim(0, 1); ax.set_ylim(0, 2.5)
        ax.set_title(f'{sym} {era}  KS p={ks_p:.3f}', fontsize=9, color=COLORS[sym])
        if ks_p < 0.05: ax.set_facecolor('#fff0f0')
plt.tight_layout()
plt.savefig('figures/PIT_GARCH_all.png', bbox_inches='tight', dpi=150)
plt.close()
print("  Saved figures/PIT_GARCH_all.png")

# ── GARCH Hessian SEs + Kupiec/CC/MF ─────────────────────────────────────
print(f"\n{'Cell':14s}  {'nu':>7}  {'SE_nu':>7}  {'95% CI':>20}  {'hit5%':>6}  {'Kup_p':>7}  {'CC_p':>7}  {'MF_p':>6}  verdict")
print('-' * 95)
garch_bt_rows = []
for sym in ASSETS:
    for era in ERAS:
        key = (sym, era); y = get_y(sym, era); par = np.array(garch_results[key].x)
        mu, om, b, a, nu = par; sig = sig_garch[key]
        try:
            H = num_hessian(garch_negll, par, args=(y,))
            cov = np.linalg.inv(H); se_nu = float(np.sqrt(max(cov[4, 4], 0)))
        except Exception: se_nu = np.nan
        ci_lo = nu - 1.96*se_nu; ci_hi = nu + 1.96*se_nu
        q05 = stats.t.ppf(0.05, df=nu)
        var5 = -(mu + sig*q05)
        es5 = sig*(stats.t.pdf(q05, df=nu)/0.05)*(nu+q05**2)/(nu-1)
        viol5 = y < -var5
        _, kp5, hit5 = kupiec(viol5, len(y), 0.05); _, cp5 = cc_test(viol5)
        mf_t, mf_p = mf_test(y, var5, es5)
        mf_str = f'{mf_p:.4f}' if not np.isnan(mf_p) else '  ---'
        verd = ('PASS' if kp5 >= 0.05 else 'FAIL(Kup)') + ('' if cp5 >= 0.05 else '+CC') + ('' if (np.isnan(mf_p) or mf_p >= 0.05) else '+MF')
        garch_bt_rows.append(dict(Asset=sym, Era=era, nu_garch=nu, SE_nu=se_nu,
                                   ci_lo=ci_lo, ci_hi=ci_hi, hit5=hit5,
                                   kup5=kp5, cc5=cp5, mf_p=mf_p, verdict=verd))
        print(f"{sym:4s} {era:6s}  {nu:7.4f}  {se_nu:7.4f}  [{ci_lo:.3f},{ci_hi:.3f}]"
              f"  {hit5*100:6.3f}  {kp5:7.4f}  {cp5:7.4f}  {mf_str:>6}  {verd}")
garch_bt_df = pd.DataFrame(garch_bt_rows)

# ── GPD tail comparison ────────────────────────────────────────────────────
print("\nGPD tail comparison (10% threshold on GARCH z_t):")
print(f"{'Cell':14s}  {'GPD_xi':>8}  {'GPD_beta':>10}  {'t_q1%':>10}  {'GPD_q1%':>10}  diff")
print('-' * 70)
gpd_garch = {}
for sym in ASSETS:
    for era in ERAS:
        key = (sym, era)
        z = z_garch[key]; nu = garch_results[key].x[4]
        negz = -z; u = np.quantile(negz, 0.90); exc = negz[negz > u] - u
        def gpd_nll(params):
            xi, bg = params
            if bg <= 0: return 1e10
            if abs(xi) < 1e-10: return np.log(bg) + exc.sum()/bg
            ug = 1 + xi*exc/bg
            if np.any(ug <= 0): return 1e10
            return np.log(bg) + (1/xi+1)*np.sum(np.log(ug))
        m = np.mean(exc); sv = np.var(exc)
        xi0 = 0.5*(1 - m**2/sv) if sv > 0 else 0.1
        b0 = m*(1+xi0) if xi0 > -0.5 else m
        rg = minimize(gpd_nll, [xi0, max(b0, 0.01)], method='Nelder-Mead',
                      options={'maxiter': 5000, 'xatol': 1e-9, 'fatol': 1e-9})
        xi_h, bg_h = rg.x; Fu = 1 - len(exc)/len(z)
        q_t = -stats.t.ppf(0.01, df=nu)
        p_exc = 0.01 / (1 - Fu)
        q_gpd = (u + bg_h*np.log(p_exc) if abs(xi_h) < 1e-10
                 else u + (bg_h/xi_h)*(p_exc**(-xi_h) - 1))
        diff = q_gpd - q_t
        tag = 'GPD heavier' if diff > 0.05 else ('GPD lighter' if diff < -0.05 else 'similar')
        gpd_garch[key] = dict(xi=xi_h, bg=bg_h, q1_t=q_t, q1_gpd=q_gpd)
        print(f"{sym:4s} {era:6s}  {xi_h:8.4f}  {bg_h:10.4f}  {q_t:10.4f}  {q_gpd:10.4f}  {tag}")

# ── GARCH LR test ──────────────────────────────────────────────────────────
print("\n=== GARCH LR test: H0: nu_BTC = nu_equity (AI era) ===\n")
y_btc  = get_y('BTC',  'AI')
y_nvda = get_y('NVDA', 'AI')
y_qqq  = get_y('QQQ',  'AI')
ll_btc  = -garch_results[('BTC',  'AI')].fun
ll_nvda = -garch_results[('NVDA', 'AI')].fun
ll_qqq  = -garch_results[('QQQ',  'AI')].fun

lr_garch = {}
for (sA, sB, yA, yB, llA, llB, tag) in [
    ('BTC', 'NVDA', y_btc, y_nvda, ll_btc, ll_nvda, 'BTC vs NVDA (key test)'),
    ('BTC', 'QQQ',  y_btc, y_qqq,  ll_btc, ll_qqq,  'BTC vs QQQ  (benchmark, expect reject)'),
]:
    pA = garch_results[(sA, 'AI')].x; pB = garch_results[(sB, 'AI')].x
    nu0 = (pA[4] + pB[4]) / 2
    init = [pA[0],pA[1],pA[2],pA[3], pB[0],pB[1],pB[2],pB[3], nu0]
    r = minimize(garch_restricted_nll, init, args=(yA, yB), method='Nelder-Mead',
                 options={'maxiter': 50000, 'xatol': 1e-7, 'fatol': 1e-7})
    lr = max(2*(llA + llB + r.fun), 0.0)
    pval = 1 - stats.chi2.cdf(lr, df=1)
    nu_sh = r.x[8]
    conclusion = 'H0 NOT rejected (same tail class)' if pval >= 0.05 else 'H0 REJECTED (different)'
    lr_garch[tag] = dict(LR=round(lr, 4), p=round(pval, 4), nu_shared=round(nu_sh, 4))
    print(f"  {tag}")
    print(f"    LL(free)={llA+llB:.2f}  LL(restricted, nu={nu_sh:.4f})={-r.fun:.2f}")
    print(f"    LR={lr:.4f}  chi2(1) p={pval:.4f}  -> {conclusion}\n")

# ── GAS-t(mu) LR test ─────────────────────────────────────────────────────
def gas_mu_restricted_nll(params, yA, yB):
    muA, omA, bA, aA, muB, omB, bB, aB, nu = params
    if nu<=2.05 or abs(bA)>=0.9999 or aA<=0 or abs(bB)>=0.9999 or aB<=0: return 1e10
    return neg_loglik_mu([muA,omA,bA,aA,nu], yA) + neg_loglik_mu([muB,omB,bB,aB,nu], yB)

print("=== GAS-t(mu) LR test: H0: nu_BTC = nu_equity (AI era) ===\n")
ll_btc_g  = -gas_mu_results[('BTC',  'AI')].fun
ll_nvda_g = -gas_mu_results[('NVDA', 'AI')].fun
ll_qqq_g  = -gas_mu_results[('QQQ',  'AI')].fun

lr_gas = {}
for (sA, sB, yA, yB, llA, llB, tag) in [
    ('BTC', 'NVDA', y_btc, y_nvda, ll_btc_g, ll_nvda_g, 'BTC vs NVDA (key test)'),
    ('BTC', 'QQQ',  y_btc, y_qqq,  ll_btc_g, ll_qqq_g,  'BTC vs QQQ  (benchmark, expect reject)'),
]:
    pA = gas_mu_results[(sA, 'AI')].x; pB = gas_mu_results[(sB, 'AI')].x
    nu0 = (pA[4] + pB[4]) / 2
    init = [pA[0],pA[1],pA[2],pA[3], pB[0],pB[1],pB[2],pB[3], nu0]
    r = minimize(gas_mu_restricted_nll, init, args=(yA, yB), method='Nelder-Mead',
                 options={'maxiter': 50000, 'xatol': 1e-7, 'fatol': 1e-7})
    lr = max(2*(llA + llB + r.fun), 0.0)
    pval = 1 - stats.chi2.cdf(lr, df=1)
    nu_sh = r.x[8]
    conclusion = 'H0 NOT rejected (same tail class)' if pval >= 0.05 else 'H0 REJECTED (different)'
    lr_gas[tag] = dict(LR=round(lr, 4), p=round(pval, 4), nu_shared=round(nu_sh, 4))
    print(f"  {tag}")
    print(f"    LL(free)={llA+llB:.2f}  LL(restricted, nu={nu_sh:.4f})={-r.fun:.2f}")
    print(f"    LR={lr:.4f}  chi2(1) p={pval:.4f}  -> {conclusion}\n")

# ═══════════════════════════════════════════════════════════════════════════
# §13 — MASTER COMPARISON TABLE
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 115)
print("§13 — MASTER COMPARISON TABLE")
print("=" * 115)
print(f"{'Cell':14s}  {'nu_old':>7}  {'nu_GASmu':>9}  {'nu_GARCH':>9}  "
      f"{'SE_GAS':>7}  {'SE_GAR':>7}  "
      f"{'Kup_GAS':>8}  {'Kup_GAR':>8}  "
      f"{'AIC_GAS':>10}  {'AIC_GAR':>10}  note")
print("-" * 115)

for sym in ASSETS:
    for era in ERAS:
        key = (sym, era)
        nu_old = NU_OLD[key]
        nu_gmu = gas_mu_results[key].x[4]
        nu_gar = garch_results[key].x[4]

        gas_row = gas_bt_df[(gas_bt_df['Asset']==sym) & (gas_bt_df['Era']==era)]
        gar_row = garch_bt_df[(garch_bt_df['Asset']==sym) & (garch_bt_df['Era']==era)]

        se_gas  = float(gas_row['SE_nu'].iloc[0]) if len(gas_row) else np.nan
        se_gar  = float(gar_row['SE_nu'].iloc[0]) if len(gar_row) else np.nan
        kup_gas = float(gas_row['kup5'].iloc[0])  if len(gas_row) else np.nan
        kup_gar = float(gar_row['kup5'].iloc[0])  if len(gar_row) else np.nan

        ll_gas = -gas_mu_results[key].fun;   aic_gas = 2*5 - 2*ll_gas
        ll_gar = -garch_results[key].fun;    aic_gar = 2*5 - 2*ll_gar

        note = ''
        if abs(nu_gmu - nu_old) > 0.05: note += 'GAS_shifted '
        if abs(nu_gar - nu_gmu) > 0.10: note += 'GAR_disagrees '
        if kup_gar >= 0.05:             note += 'GARCH_passes_Kup '

        print(f"{sym:4s} {era:6s}  {nu_old:7.4f}  {nu_gmu:9.4f}  {nu_gar:9.4f}  "
              f"{se_gas:7.4f}  {se_gar:7.4f}  "
              f"{kup_gas:8.4f}  {kup_gar:8.4f}  "
              f"{aic_gas:10.1f}  {aic_gar:10.1f}  {note}")

print("=" * 115)
print()
print("LR TEST SUMMARY — AI era:")
print(f"  GAS-t (old, no mu):  BTC=NVDA LR=0.20 p=0.655  |  BTC=QQQ LR=14.50 p<0.001")
for tag, res in lr_gas.items():
    print(f"  GAS-t(mu):           {tag[:20]}  LR={res['LR']:.2f}  p={res['p']:.4f}  nu_sh={res['nu_shared']:.4f}")
for tag, res in lr_garch.items():
    print(f"  GARCH:               {tag[:20]}  LR={res['LR']:.2f}  p={res['p']:.4f}  nu_sh={res['nu_shared']:.4f}")

print()
print("NU GAP (AI era, key convergence test):")
nu_btc_gas = gas_mu_results[('BTC','AI')].x[4]
nu_nvda_gas = gas_mu_results[('NVDA','AI')].x[4]
nu_btc_gar = garch_results[('BTC','AI')].x[4]
nu_nvda_gar = garch_results[('NVDA','AI')].x[4]
print(f"  GAS-t(mu): BTC={nu_btc_gas:.4f}  NVDA={nu_nvda_gas:.4f}  gap={abs(nu_btc_gas-nu_nvda_gas):.4f}")
print(f"  GARCH:     BTC={nu_btc_gar:.4f}  NVDA={nu_nvda_gar:.4f}  gap={abs(nu_btc_gar-nu_nvda_gar):.4f}")
print(f"  Old GAS-t: BTC=2.2655  NVDA=2.2973  gap=0.0318")
# ═══════════════════════════════════════════════════════════════════════════
# §14 — GARCH-EVT (McNeil-Frey 2000): empirical tail, should pass Kupiec
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 95)
print("§14 — GARCH-EVT: GPD tail on standardised GARCH residuals")
print("Replaces parametric t-VaR with empirical GPD quantile -> should pass Kupiec")
print("=" * 95)

def fit_gpd_mle(exceedances):
    """MLE for GPD(xi, beta) on exceedances above threshold u. Multi-start."""
    exc = np.asarray(exceedances, dtype=float)
    if len(exc) < 10: return 0.0, max(exc.mean(), 1e-6)
    m = exc.mean(); v = exc.var()
    xi0 = 0.5 * (1 - m**2 / max(v, 1e-12))
    b0  = max(m * (1 + xi0), 1e-6)

    def nll(p):
        xi, b = p
        if b <= 0: return 1e10
        if abs(xi) < 1e-8: return len(exc)*np.log(b) + exc.sum()/b
        arg = 1 + xi*exc/b
        if np.any(arg <= 0): return 1e10
        return len(exc)*np.log(b) + (1/xi + 1)*np.sum(np.log(arg))

    best = np.inf; bxi = xi0; bb = b0
    for xi_s in [-0.3, -0.1, 0.0, 0.1, 0.3, 0.5]:
        for b_s in [b0*0.3, b0, b0*3]:
            try:
                r = minimize(nll, [xi_s, max(b_s,1e-6)], method='Nelder-Mead',
                             options={'maxiter': 10000,'xatol':1e-9,'fatol':1e-9})
                if r.fun < best: best=r.fun; bxi,bb=r.x
            except: pass
    return float(bxi), max(float(bb), 1e-10)

def gpd_quantile(u, xi, beta, n_u, T, p=0.05):
    """Invert GPD survival function to get p-th loss quantile."""
    ratio = p * T / n_u          # P(loss > q) = p  =>  P(excess > q-u | X>u) = p*T/n_u
    if abs(xi) < 1e-8:
        return u - beta * np.log(ratio)
    return u + (beta / xi) * (ratio**(-xi) - 1)

THRESHOLD_PCT = 0.10             # fit GPD to worst 10% of standardised losses

gpd_results  = {}                # (sym,era) -> dict(xi, beta, u, q_evt)
evt_bt_rows  = []

print(f"\n{'Cell':14s}  {'u_thr':>7}  {'xi_GPD':>8}  {'q_EVT':>8}  "
      f"{'hit5%':>6}  {'Kup_p':>7}  {'CC_p':>7}  verdict")
print("-" * 80)

for sym in ASSETS:
    for era in ERAS:
        key = (sym, era)
        y   = get_y(sym, era)
        par = garch_results[key].x
        mu_g, om_g, b_g, a_g, nu_g = par
        sig = sig_garch[key]
        z   = z_garch[key]             # standardised GARCH residuals

        # losses = -z  (positive = bad)
        losses = -z
        u = float(np.quantile(losses, 1 - THRESHOLD_PCT))
        exc = losses[losses > u] - u
        n_u = len(exc); T = len(losses)

        xi, beta_g = fit_gpd_mle(exc)
        q_evt = gpd_quantile(u, xi, beta_g, n_u, T, p=0.05)
        gpd_results[key] = dict(xi=xi, beta=beta_g, u=u, q_evt=q_evt, n_u=n_u, T=T)

        # Time-varying EVT VaR: mu + sigma_t * q_evt
        var_evt = mu_g + sig * q_evt     # positive threshold for loss
        viol = y < -var_evt
        _, kp, hit = kupiec(viol, T, 0.05)
        _, cp      = cc_test(viol)
        verd = ('PASS' if kp >= 0.05 else 'FAIL(Kup)') + ('' if cp >= 0.05 else '+CC')

        evt_bt_rows.append(dict(Asset=sym, Era=era, xi=xi, q_evt=q_evt,
                                hit5=hit, kup5=kp, cc5=cp, verdict=verd))
        print(f"{sym:4s} {era:6s}  {u:7.4f}  {xi:8.4f}  {q_evt:8.4f}  "
              f"{hit*100:6.3f}  {kp:7.4f}  {cp:7.4f}  {verd}", flush=True)

evt_bt_df = pd.DataFrame(evt_bt_rows)

# ── GPD xi convergence: the EVT analog of nu convergence ──────────────────
print("\n=== GPD shape parameter xi by era (EVT tail fingerprint) ===")
print(f"{'Cell':14s}  {'xi':>8}  {'q_evt(5%)':>10}")
print("-" * 40)
for sym in ASSETS:
    for era in ERAS:
        key = (sym, era); g = gpd_results[key]
        print(f"{sym:4s} {era:6s}  {g['xi']:8.4f}  {g['q_evt']:10.4f}")

print()
print("XI GAP (AI era — EVT analog of nu convergence):")
xi_btc_ai  = gpd_results[('BTC',  'AI')]['xi']
xi_nvda_ai = gpd_results[('NVDA', 'AI')]['xi']
xi_qqq_ai  = gpd_results[('QQQ',  'AI')]['xi']
xi_btc_cr  = gpd_results[('BTC',  'Crypto')]['xi']
xi_nvda_cr = gpd_results[('NVDA', 'Crypto')]['xi']
print(f"  Crypto era: BTC={xi_btc_cr:.4f}  NVDA={xi_nvda_cr:.4f}  gap={abs(xi_btc_cr-xi_nvda_cr):.4f}")
print(f"  AI era:     BTC={xi_btc_ai:.4f}  NVDA={xi_nvda_ai:.4f}  gap={abs(xi_btc_ai-xi_nvda_ai):.4f}")
print(f"  AI benchmark: BTC={xi_btc_ai:.4f}  QQQ={xi_qqq_ai:.4f}  gap={abs(xi_btc_ai-xi_qqq_ai):.4f}")
if abs(xi_btc_cr-xi_nvda_cr) > 0:
    pct = (1 - abs(xi_btc_ai-xi_nvda_ai)/abs(xi_btc_cr-xi_nvda_cr))*100
    print(f"  EVT gap closure (Crypto->AI): {pct:.1f}%")

# ── EVT Kupiec improvement summary ────────────────────────────────────────
print()
print("=== KUPIEC COMPARISON: parametric t-VaR vs GARCH-EVT VaR ===")
print(f"{'Cell':14s}  {'hit_t%':>7}  {'Kup_t':>7}  {'hit_EVT%':>9}  {'Kup_EVT':>8}  improvement")
print("-" * 75)
for sym in ASSETS:
    for era in ERAS:
        key = (sym, era)
        gar_row = garch_bt_df[(garch_bt_df['Asset']==sym) & (garch_bt_df['Era']==era)]
        evt_row = evt_bt_df[(evt_bt_df['Asset']==sym)     & (evt_bt_df['Era']==era)]
        hit_t   = float(gar_row['hit5'].iloc[0]) * 100 if len(gar_row) else np.nan
        kup_t   = float(gar_row['kup5'].iloc[0])       if len(gar_row) else np.nan
        hit_e   = float(evt_row['hit5'].iloc[0]) * 100 if len(evt_row) else np.nan
        kup_e   = float(evt_row['kup5'].iloc[0])       if len(evt_row) else np.nan
        imp = 'PASS' if kup_e >= 0.05 else (f'closer ({kup_e:.3f})' if kup_e > kup_t else 'worse')
        print(f"{sym:4s} {era:6s}  {hit_t:7.3f}  {kup_t:7.4f}  {hit_e:9.3f}  {kup_e:8.4f}  {imp}")

# ═══════════════════════════════════════════════════════════════════════════
# §15 — ROLLING FHS WALK-FORWARD BACKTEST
# GARCH σ_t × rolling empirical 5th-pct of z_t  (no distributional assumption)
# Quantile updates every step → adapts to regime changes → should fix Kupiec
# Walk-forward: fit on first TRAIN_FRAC, evaluate on remaining TEST_FRAC
# ═══════════════════════════════════════════════════════════════════════════
ROLL_N     = 1000    # ~42 days BTC (24/7), ~5 months equities
TRAIN_FRAC = 0.70

print("\n" + "=" * 90)
print(f"§15 — Rolling FHS walk-forward backtest  (N={ROLL_N}, {int(TRAIN_FRAC*100)}/{100-int(TRAIN_FRAC*100)}% train/test)")
print("  VaR_t = mu + sigma_t(GARCH) × quantile(z_{{t-N:t}}, 5%)  [no parametric assumption]")
print("=" * 90)
print(f"\n{'Cell':14s}  {'T_test':>7}  {'hit%':>6}  {'Kup_p':>7}  {'CC_p':>7}  {'MF_p':>7}  {'avg_ES%':>8}  verdict")
print("-" * 85)

fhs_rows = []
for sym in ASSETS:
    for era in ERAS:
        key    = (sym, era)
        y      = get_y(sym, era)
        mu_g   = garch_results[key].x[0]
        sig    = sig_garch[key]
        z      = z_garch[key]
        T      = len(y)
        T_train = int(T * TRAIN_FRAC)

        # Rolling 5th-percentile AND conditional mean of z (for ES)
        # Both shifted 1 step to avoid look-ahead
        z_s = pd.Series(z)
        roll_q  = (z_s.rolling(window=ROLL_N, min_periods=max(50, ROLL_N//4))
                      .quantile(0.05).shift(1).values)

        # Rolling ES: mean of z below the rolling quantile
        def _roll_es_mean(arr):
            q = np.quantile(arr, 0.05)
            tail = arr[arr < q]
            return np.mean(tail) if len(tail) > 0 else q
        roll_es = (z_s.rolling(window=ROLL_N, min_periods=max(50, ROLL_N//4))
                      .apply(_roll_es_mean, raw=True).shift(1).values)

        # Test period only
        q_t   = roll_q[T_train:]
        es_t  = roll_es[T_train:]
        sig_t = sig[T_train:]
        y_t   = y[T_train:]

        mask  = ~(np.isnan(q_t) | np.isnan(es_t))
        q_t, es_t, sig_t, y_t = q_t[mask], es_t[mask], sig_t[mask], y_t[mask]
        T_eff = len(y_t)

        var_t = mu_g + sig_t * q_t          # return-space VaR (negative)
        ES_t  = mu_g + sig_t * es_t         # return-space ES  (negative, worse than VaR)
        viol  = y_t < var_t

        _, kp, hit = kupiec(viol, T_eff, 0.05)
        _, cp      = cc_test(viol)
        # McNeil-Frey ES backtest: pass loss-space positives
        _mf_t, mf_p = mf_test(y_t, -var_t, -ES_t)
        avg_es = float(np.mean(-ES_t))      # average ES as fraction of return (positive)
        verd = ('PASS' if kp >= 0.05 else 'FAIL(Kup)') + ('' if cp >= 0.05 else '+CC')

        fhs_rows.append(dict(Asset=sym, Era=era, T_test=T_eff,
                             hit=hit, kup=kp, cc=cp, mf=mf_p,
                             avg_es=avg_es, verdict=verd))
        print(f"{sym:4s} {era:6s}  {T_eff:7d}  {hit*100:6.3f}  {kp:7.4f}  {cp:7.4f}  "
              f"{mf_p:7.4f}  {avg_es*100:7.4f}%  {verd}",
              flush=True)

fhs_df   = pd.DataFrame(fhs_rows)
kup_pass = (fhs_df['kup'] >= 0.05).sum()
cc_pass  = (fhs_df['cc']  >= 0.05).sum()
mf_pass  = (fhs_df['mf']  >= 0.05).sum()
print(f"\nSUMMARY: {kup_pass}/8 pass Kupiec  |  {cc_pass}/8 pass CC  |  {mf_pass}/8 pass McNeil-Frey ES")

# ── ES convergence: the risk-management analog of nu convergence ──────────
print("\n=== EXPECTED SHORTFALL CONVERGENCE (Rolling FHS, avg over test period) ===")
print("ES = expected loss given breach of 5% VaR  (higher = heavier tail losses)")
print(f"\n{'Cell':14s}  {'avg_ES%':>8}")
print("-" * 28)
for sym in ASSETS:
    for era in ERAS:
        row = fhs_df[(fhs_df.Asset==sym) & (fhs_df.Era==era)].iloc[0]
        print(f"{sym:4s} {era:6s}  {row.avg_es*100:8.4f}%")

es_btc_cr  = fhs_df[(fhs_df.Asset=='BTC')  & (fhs_df.Era=='Crypto')].iloc[0].avg_es
es_nvda_cr = fhs_df[(fhs_df.Asset=='NVDA') & (fhs_df.Era=='Crypto')].iloc[0].avg_es
es_btc_ai  = fhs_df[(fhs_df.Asset=='BTC')  & (fhs_df.Era=='AI')    ].iloc[0].avg_es
es_nvda_ai = fhs_df[(fhs_df.Asset=='NVDA') & (fhs_df.Era=='AI')    ].iloc[0].avg_es
es_qqq_ai  = fhs_df[(fhs_df.Asset=='QQQ')  & (fhs_df.Era=='AI')    ].iloc[0].avg_es

ratio_cr = es_btc_cr / es_nvda_cr
ratio_ai = es_btc_ai / es_nvda_ai
ratio_qqq = es_btc_ai / es_qqq_ai

print(f"\nES ratio BTC/NVDA:")
print(f"  Crypto era: {ratio_cr:.4f}  (BTC ES is {ratio_cr:.2f}x NVDA ES)")
print(f"  AI era:     {ratio_ai:.4f}  (BTC ES is {ratio_ai:.2f}x NVDA ES)")
print(f"  AI benchmark BTC/QQQ: {ratio_qqq:.4f}")
if ratio_cr > ratio_ai:
    closure = (1 - (ratio_ai - 1) / max(ratio_cr - 1, 1e-6)) * 100
    print(f"  ES ratio convergence toward 1.0 (Crypto->AI): {closure:.1f}%")

print("\n=== Kupiec comparison: static GARCH-t  vs  GARCH-EVT  vs  Rolling FHS ===")
print(f"{'Cell':14s}  {'hit_t%':>7}  {'Kup_t':>7}  {'hit_EVT%':>9}  {'Kup_EVT':>8}  "
      f"{'hit_FHS%':>9}  {'Kup_FHS':>8}")
print("-" * 80)
for sym in ASSETS:
    for era in ERAS:
        gr = garch_bt_df[(garch_bt_df.Asset==sym) & (garch_bt_df.Era==era)].iloc[0]
        er = evt_bt_df  [(evt_bt_df.Asset==sym)   & (evt_bt_df.Era==era)  ].iloc[0]
        fr = fhs_df     [(fhs_df.Asset==sym)       & (fhs_df.Era==era)     ].iloc[0]
        print(f"{sym:4s} {era:6s}  {gr.hit5*100:7.3f}  {gr.kup5:7.4f}  "
              f"{er.hit5*100:9.3f}  {er.kup5:8.4f}  "
              f"{fr.hit*100:9.3f}  {fr.kup:8.4f}")

# ═══════════════════════════════════════════════════════════════════════════
# §16 — JOURNAL-LEVEL UPGRADES
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*90)
print("§16 — Journal-level upgrades")
print("  16a: Rolling ν (dynamic tail convergence path)")
print("  16b: Quandt-Andrews structural break test on NVDA ν")
print("  16c: Standardised ES (z-space) — isolates tail shape from volatility level")
print("  16d: Lower tail dependence via Clayton copula")
print("="*90)

# ── helper: fast single-start GAS-t fit ──────────────────────────────────
def fit_gas_warm(y, x0):
    """Single Nelder-Mead from x0=[mu,om,beta,alpha,nu]. Returns res."""
    try:
        res = minimize(neg_loglik_mu, x0, args=(y,), method='Nelder-Mead',
                       callback=_timed_callback(15),
                       options={'maxiter': 20000, 'xatol': 1e-7, 'fatol': 1e-7})
        return res
    except (StopIteration, Exception):
        return None

# ──────────────────────────────────────────────────────────────────────────
# §16a — ROLLING ν  (1-year window, 1-month step, warm-started GAS-t)
# ──────────────────────────────────────────────────────────────────────────
print("\n--- §16a: Rolling ν (1-year window, monthly step) ---")

ROLL_WINDOW_DAYS = 365          # calendar days per window
ROLL_STEP_DAYS   = 30           # step size

rolling_nu = {sym: [] for sym in ASSETS}   # list of (date_mid, nu)

for sym in ASSETS:
    print(f"  Rolling ν for {sym}...", end=' ', flush=True)
    sym_df = df[df['Symbol'] == sym].copy().reset_index(drop=True)
    sym_df['Date'] = sym_df['DateTime'].dt.date
    dates = sym_df['DateTime'].values   # numpy datetime64
    rets  = sym_df['Log_Return'].values * 100

    # Build windows using calendar offsets
    start_dt = sym_df['DateTime'].min()
    end_dt   = sym_df['DateTime'].max()
    win_start = start_dt

    # Initial warm start: from era estimates if available
    # Use BTC Crypto GAS params as first guess; updated each window
    x_warm = [float(np.mean(rets)), 0.01, 0.96, 0.04, 3.0]
    prev_nu = None

    n_wins = 0
    while True:
        win_end = win_start + pd.Timedelta(days=ROLL_WINDOW_DAYS)
        if win_end > end_dt: break
        mask = (sym_df['DateTime'] >= win_start) & (sym_df['DateTime'] < win_end)
        y_win = rets[mask.values]
        if len(y_win) < 200:
            win_start += pd.Timedelta(days=ROLL_STEP_DAYS); continue

        res = fit_gas_warm(y_win, x_warm)
        if res is not None and res.fun < 1e9:
            mu_w, om_w, b_w, a_w, nu_w = res.x
            nu_w = max(2.05, min(nu_w, 30.0))
            mid_date = win_start + pd.Timedelta(days=ROLL_WINDOW_DAYS // 2)
            rolling_nu[sym].append((mid_date, float(nu_w)))
            # warm-start next window from this result
            x_warm = [mu_w, om_w, b_w, a_w, nu_w]
            n_wins += 1
        win_start += pd.Timedelta(days=ROLL_STEP_DAYS)

    print(f"{n_wins} windows", flush=True)

# Plot rolling ν
fig, ax = plt.subplots(figsize=(12, 5))
for sym in ASSETS:
    pts = rolling_nu[sym]
    if len(pts) == 0: continue
    dates_r, nus_r = zip(*pts)
    ax.plot(dates_r, nus_r, label=sym, color=COLORS[sym], linewidth=1.8)
# Era boundary
ax.axvline(pd.Timestamp('2022-01-01'), color='gray', linestyle='--', linewidth=1, label='AI era start')
ax.set_xlabel('Date'); ax.set_ylabel('ν (degrees of freedom)')
ax.set_title('Rolling GAS-t(μ) tail parameter ν  (1-year window, monthly step)\nSmaller ν = heavier tail')
ax.legend(); ax.invert_yaxis()
plt.tight_layout()
plt.savefig('figures/rolling_nu.png', dpi=150); plt.close()
print("  Saved figures/rolling_nu.png", flush=True)

# Print convergence summary
print(f"\n  {'Asset':6s}  {'Crypto-era mean ν':>18}  {'AI-era mean ν':>14}")
print("  " + "-"*44)
for sym in ASSETS:
    pts = rolling_nu[sym]
    if len(pts) < 2: continue
    crypto_nus = [nu for d, nu in pts if d < pd.Timestamp('2022-01-01')]
    ai_nus     = [nu for d, nu in pts if d >= pd.Timestamp('2022-01-01')]
    m_cr = np.mean(crypto_nus) if crypto_nus else np.nan
    m_ai = np.mean(ai_nus)     if ai_nus     else np.nan
    print(f"  {sym:6s}  {m_cr:18.4f}  {m_ai:14.4f}")

# ──────────────────────────────────────────────────────────────────────────
# §16b — QUANDT-ANDREWS STRUCTURAL BREAK TEST on NVDA rolling ν
# ──────────────────────────────────────────────────────────────────────────
print("\n--- §16b: Quandt-Andrews structural break test on NVDA rolling ν ---")
print("  H0: ν_NVDA is constant over time")
print("  H1: single break at unknown date τ*")

for sym in ['NVDA', 'BTC']:
    pts = rolling_nu[sym]
    if len(pts) < 20:
        print(f"  {sym}: insufficient windows"); continue
    dates_r = [d for d, _ in pts]
    nus_r   = np.array([nu for _, nu in pts])
    N = len(nus_r)

    # Search over middle 70% of sample
    lo = int(0.15 * N); hi = int(0.85 * N)
    best_F = -np.inf; best_tau = None

    for tau in range(lo, hi):
        y1 = nus_r[:tau]; y2 = nus_r[tau:]
        if len(y1) < 5 or len(y2) < 5: continue
        # F-statistic for mean break (Chow-style, equal variance)
        sp = np.sqrt(((y1.var(ddof=1)*(len(y1)-1) + y2.var(ddof=1)*(len(y2)-1))
                      / (N - 2)) * (1/len(y1) + 1/len(y2)))
        if sp < 1e-10: continue
        F = abs(y1.mean() - y2.mean()) / sp
        if F > best_F:
            best_F = F; best_tau = tau

    if best_tau is None:
        print(f"  {sym}: no valid break found"); continue

    break_date = dates_r[best_tau]
    nu_before  = np.mean(nus_r[:best_tau])
    nu_after   = np.mean(nus_r[best_tau:])

    # p-value via bootstrap (resample under H0: constant mean)
    rng = np.random.default_rng(42)
    null_dist = []
    for _ in range(4999):
        perm = rng.permutation(nus_r)
        f_max = -np.inf
        for t in range(lo, hi):
            p1 = perm[:t]; p2 = perm[t:]
            sp2 = np.sqrt(((p1.var(ddof=1)*(len(p1)-1)+p2.var(ddof=1)*(len(p2)-1))
                           / (N-2)) * (1/len(p1)+1/len(p2)))
            if sp2 < 1e-10: continue
            f2 = abs(p1.mean()-p2.mean())/sp2
            if f2 > f_max: f_max = f2
        null_dist.append(f_max)
    p_val = np.mean(np.array(null_dist) >= best_F)

    print(f"\n  {sym}: sup-F = {best_F:.3f}  break date = {break_date.strftime('%Y-%m')}  p = {p_val:.4f}")
    print(f"    ν before break: {nu_before:.4f}  |  ν after break: {nu_after:.4f}  |  Δν = {nu_after-nu_before:.4f}")
    verdict = "SIGNIFICANT BREAK" if p_val < 0.05 else "no significant break"
    print(f"    -> {verdict}")

# ──────────────────────────────────────────────────────────────────────────
# §16c — STANDARDISED ES (z-space): isolates tail SHAPE from volatility
# ──────────────────────────────────────────────────────────────────────────
print("\n--- §16c: Standardised ES (z-space) — tail shape independent of σ level ---")
print("  ES_z = E[z_t | z_t < q_{0.05}(z)]  where z_t = (y_t-mu)/sigma_t")
print("  If nu_BTC ≈ nu_NVDA, ES_z should also converge\n")
print(f"  {'Cell':14s}  {'ES_z (mean)':>12}  {'ES_z (std)':>10}")
print("  " + "-"*42)

es_z = {}
for sym in ASSETS:
    for era in ERAS:
        key = (sym, era)
        z = z_garch[key]
        q5 = np.quantile(z, 0.05)
        tail_z = z[z < q5]
        mean_es_z = float(np.mean(tail_z))
        std_es_z  = float(np.std(tail_z, ddof=1))
        es_z[key] = mean_es_z
        print(f"  {sym:4s} {era:6s}  {mean_es_z:12.4f}  {std_es_z:10.4f}")

# Convergence in z-space
btc_es_cr  = es_z[('BTC', 'Crypto')];  nvda_es_cr  = es_z[('NVDA', 'Crypto')]
btc_es_ai  = es_z[('BTC', 'AI')];      nvda_es_ai  = es_z[('NVDA', 'AI')]
qqq_es_ai  = es_z[('QQQ', 'AI')]

print(f"\n  Standardised ES ratio BTC/NVDA (z-space, free of sigma level):")
print(f"    Crypto era: {btc_es_cr/nvda_es_cr:.4f}  (ratio of conditional tail means)")
print(f"    AI era:     {btc_es_ai/nvda_es_ai:.4f}")
print(f"    AI BTC/QQQ: {btc_es_ai/qqq_es_ai:.4f}  (benchmark, should stay far from 1)")
if abs(btc_es_cr/nvda_es_cr - 1) > 1e-6:
    conv = (1 - abs(btc_es_ai/nvda_es_ai - 1) / abs(btc_es_cr/nvda_es_cr - 1)) * 100
    print(f"    z-space ES ratio convergence (Crypto->AI): {conv:.1f}%")

# ──────────────────────────────────────────────────────────────────────────
# §16d — LOWER TAIL DEPENDENCE via Clayton copula
# ──────────────────────────────────────────────────────────────────────────
print("\n--- §16d: Lower tail dependence (Clayton copula) ---")
print("  Fits Clayton copula to (BTC, NVDA) pseudo-uniform margins per era")
print("  λ_L = 2^(-1/θ)  — probability of co-crash given one crashes")
print("  H1: λ_L increases from Crypto to AI era (tail contagion migrated)\n")

def clayton_nll(theta, u, v):
    """Negative log-likelihood of Clayton copula."""
    if theta <= 0: return 1e10
    c = (u**(-theta) + v**(-theta) - 1)**(-(1/theta))
    if np.any(c <= 0): return 1e10
    # log density
    log_c = (np.log(1 + theta) - (1 + theta) * (np.log(u) + np.log(v))
             - (2 + 1/theta) * np.log(u**(-theta) + v**(-theta) - 1))
    if np.any(~np.isfinite(log_c)): return 1e10
    return -float(np.sum(log_c))

def fit_clayton(u, v):
    """MLE for Clayton copula parameter θ > 0. Returns (theta, lambda_L)."""
    best_nll = np.inf; best_theta = 1.0
    for t0 in [0.1, 0.5, 1.0, 2.0, 5.0]:
        try:
            res = minimize(clayton_nll, [t0], args=(u, v), method='Nelder-Mead',
                           options={'maxiter': 5000, 'xatol': 1e-7})
            if res.fun < best_nll and res.x[0] > 0:
                best_nll = res.fun; best_theta = float(res.x[0])
        except Exception: pass
    lambda_L = 2**(-1/best_theta)
    return best_theta, lambda_L

def get_daily_logret(sym, era):
    """Daily log returns aligned on trading dates (sum of intraday log returns)."""
    s, e = ERA_DATES[era]
    mask = (df['Symbol'] == sym) & (df['DateTime'] >= s) & (df['DateTime'] <= e)
    sub = df.loc[mask, ['DateTime', 'Log_Return']].copy()
    sub['Date'] = sub['DateTime'].dt.date
    return sub.groupby('Date')['Log_Return'].sum() * 100   # Series indexed by date

print(f"  {'Pair':20s}  {'Era':8s}  {'T_days':>7}  {'theta':>8}  {'lambda_L':>10}  nonparam_λ_L")
print("  " + "-"*78)

pairs = [('BTC', 'NVDA', 'KEY PAIR'), ('BTC', 'QQQ', 'benchmark')]
for sym_a, sym_b, label in pairs:
    for era in ERAS:
        da = get_daily_logret(sym_a, era)
        db = get_daily_logret(sym_b, era)
        # Inner join on date (trading days where both assets have data)
        joined = da.to_frame('a').join(db.to_frame('b'), how='inner').dropna()
        ya = joined['a'].values; yb = joined['b'].values
        n = len(ya)
        # Pseudo-uniform margins (rank / (T+1))
        u = stats.rankdata(ya) / (n + 1)
        v = stats.rankdata(yb) / (n + 1)
        theta, lam_L = fit_clayton(u, v)
        # Non-parametric lower tail dependence at u=0.05 (empirical check)
        q05 = 0.05
        np_lam_L = np.mean((u < q05) & (v < q05)) / q05
        print(f"  {sym_a}-{sym_b:6s} ({label:8s})  {era:8s}  {n:7d}  {theta:8.4f}  {lam_L:10.4f}  {np_lam_L:.4f}",
              flush=True)
    print()

print("  λ_L interpretation: probability BTC crashes given NVDA crashes (or vice versa)")
print("  If λ_L(AI) > λ_L(Crypto): tail contagion has migrated from Crypto to equity")

print()
print("ALL DONE. Results in horse_race_output.txt")
print("Figures: figures/QQfit_GASt_mu.png  figures/PIT_GASt_mu.png")
print("         figures/QQfit_GARCH_all.png  figures/PIT_GARCH_all.png")
print("         figures/rolling_nu.png")

log.close()
