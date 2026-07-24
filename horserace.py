"""
Horse-race: GARCH-t, GJR-GARCH-t, EGARCH-t, GAS-t, GAS-skew-t, GARCH-EVT
per asset × era.  Run standalone to verify before injecting into notebook.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, gamma as spgamma
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ── Data ──────────────────────────────────────────────────────────────────────
DATA_PATH = r'C:\Users\andre\Documents\Bachelor_Thesis\Data\Unified_Market_Data_BTC_2018_2025.csv'
raw = pd.read_csv(DATA_PATH)
raw['DateTime'] = pd.to_datetime(raw['DateTime'])
raw = raw.sort_values(['Symbol','DateTime']).reset_index(drop=True)
raw['Log_Return'] = raw.groupby('Symbol')['VWAP'].transform(
    lambda x: np.log(x / x.shift(1)))
df = raw.dropna(subset=['Log_Return']).copy()

ASSETS = ['BTC','NVDA','AMD','QQQ']
ERAS   = [('Crypto','2018-01-01','2021-12-31'),
          ('AI',    '2022-01-01','2025-12-31')]

def get_y(sym, era_start, era_end):
    mask = ((df['Symbol']==sym) &
            (df['DateTime']>=era_start) &
            (df['DateTime']<=era_end))
    return df.loc[mask,'Log_Return'].values * 100   # scale ×100 for stability

# ── Student-t log-density (scalar or array) ───────────────────────────────────
def t_logpdf(z, nu):
    """Log-pdf of standardised (mean-0, scale-1, dof nu) Student-t at z."""
    return (gammaln((nu+1)/2) - gammaln(nu/2)
            - 0.5*np.log(np.pi*(nu-2))
            - 0.5*(nu+1)*np.log(1 + z**2/(nu-2)))

# ── Hansen (1994) skewed-t log-density ───────────────────────────────────────
def skewt_logpdf(z, nu, lam):
    """
    Log-pdf of Hansen (1994) skewed-t at standardised residual z.
    nu > 2, lam in (-1, 1).
    """
    c  = spgamma((nu+1)/2) / (np.sqrt(np.pi*(nu-2)) * spgamma(nu/2))
    a  = 4*lam*c*(nu-2)/(nu-1)
    b  = np.sqrt(1 + 3*lam**2 - a**2)
    log_bc = np.log(b) + np.log(c)

    w = np.where(z < -a/b,
                 (b*z + a) / (1 - lam),
                 (b*z + a) / (1 + lam))
    return log_bc - 0.5*(nu+1)*np.log(1 + w**2/(nu-2))

# ══════════════════════════════════════════════════════════════════════════════
# Model 1: GARCH(1,1)-t
# sigma^2_t = omega + alpha*y^2_{t-1} + beta*sigma^2_{t-1}
# ══════════════════════════════════════════════════════════════════════════════
def garch_filter(params, y):
    omega, alpha, beta, nu = params
    T = len(y)
    s2 = np.empty(T)
    s2[0] = np.var(y)
    for t in range(1, T):
        s2[t] = omega + alpha*y[t-1]**2 + beta*s2[t-1]
        s2[t] = np.clip(s2[t], 1e-12, 1e6)
    return s2

def garch_negll(params, y):
    o, a, b, n = params
    if n <= 2.05 or b >= 0.9999 or a <= 0 or o <= 0 or a+b >= 0.9999:
        return 1e10
    s2 = garch_filter(params, y)
    z  = y / np.sqrt(s2)
    ll = t_logpdf(z, n) - 0.5*np.log(s2)
    return -np.sum(ll) if np.isfinite(ll.sum()) else 1e10

# ══════════════════════════════════════════════════════════════════════════════
# Model 2: GJR-GARCH(1,1)-t
# sigma^2_t = omega + (alpha + gamma*I(y_{t-1}<0))*y^2_{t-1} + beta*sigma^2_{t-1}
# ══════════════════════════════════════════════════════════════════════════════
def gjr_filter(params, y):
    omega, alpha, gamma, beta, nu = params
    T = len(y)
    s2 = np.empty(T)
    s2[0] = np.var(y)
    for t in range(1, T):
        ind = 1.0 if y[t-1] < 0 else 0.0
        s2[t] = omega + (alpha + gamma*ind)*y[t-1]**2 + beta*s2[t-1]
        s2[t] = np.clip(s2[t], 1e-12, 1e6)
    return s2

def gjr_negll(params, y):
    o, a, g, b, n = params
    if n <= 2.05 or b >= 0.9999 or a <= 0 or o <= 0 or g < 0:
        return 1e10
    if a + 0.5*g + b >= 0.9999:
        return 1e10
    s2 = gjr_filter(params, y)
    z  = y / np.sqrt(s2)
    ll = t_logpdf(z, n) - 0.5*np.log(s2)
    return -np.sum(ll) if np.isfinite(ll.sum()) else 1e10

# ══════════════════════════════════════════════════════════════════════════════
# Model 3: EGARCH(1,1)-t  (Nelson 1991)
# log(sigma^2_t) = omega + alpha*(|z_{t-1}| - E|z|) + gamma*z_{t-1} + beta*log(sigma^2_{t-1})
# E|z| under t(nu) = 2*sqrt(nu-2)*Gamma((nu+1)/2) / (sqrt(pi)*(nu-1)*Gamma(nu/2))
# ══════════════════════════════════════════════════════════════════════════════
def t_mean_abs_z(nu):
    return (2*np.sqrt(nu-2)*spgamma((nu+1)/2)
            / (np.sqrt(np.pi)*(nu-1)*spgamma(nu/2)))

def egarch_filter(params, y):
    omega, alpha, gamma, beta, nu = params
    T  = len(y)
    mz = t_mean_abs_z(nu)
    f  = np.empty(T)
    s2 = np.empty(T)
    f[0]  = np.log(np.var(y))
    s2[0] = np.exp(f[0])
    for t in range(1, T):
        z_tm1 = y[t-1] / np.sqrt(s2[t-1])
        f[t]  = omega + alpha*(abs(z_tm1) - mz) + gamma*z_tm1 + beta*f[t-1]
        s2[t] = np.exp(np.clip(f[t], -30, 30))
    return f, s2

def egarch_negll(params, y):
    o, a, g, b, n = params
    if n <= 2.05 or abs(b) >= 0.9999:
        return 1e10
    f, s2 = egarch_filter(params, y)
    z  = y / np.sqrt(s2)
    ll = t_logpdf(z, n) - 0.5*f
    return -np.sum(ll) if np.isfinite(ll.sum()) else 1e10

# ══════════════════════════════════════════════════════════════════════════════
# Model 4: GAS-t  (thesis baseline)
# f_t = log(sigma^2_t)
# u_t = (nu+1)*y^2_{t-1}/((nu-2)*sigma^2_{t-1} + y^2_{t-1}) - 1
# f_t = omega + beta*f_{t-1} + alpha*u_{t-1}
# ══════════════════════════════════════════════════════════════════════════════
def gas_t_filter(params, y):
    omega, beta, alpha, nu = params
    T  = len(y)
    f  = np.empty(T)
    s2 = np.empty(T)
    f[0]  = np.log(np.var(y))
    s2[0] = np.exp(f[0])
    for t in range(1, T):
        u     = (nu+1)*y[t-1]**2 / ((nu-2)*s2[t-1] + y[t-1]**2) - 1
        f[t]  = omega + beta*f[t-1] + alpha*u
        s2[t] = np.clip(np.exp(f[t]), 1e-12, 1e6)
    return f, s2

def gas_t_negll(params, y):
    o, b, a, n = params
    if n <= 2.05 or abs(b) >= 0.9999 or a <= 0:
        return 1e10
    f, s2 = gas_t_filter(params, y)
    z  = y / np.sqrt(s2)
    ll = t_logpdf(z, n) - 0.5*f
    return -np.sum(ll) if np.isfinite(ll.sum()) else 1e10

# ══════════════════════════════════════════════════════════════════════════════
# Model 5: GAS-skew-t  (Hansen 1994 density, score-driven log-variance)
# Score of skew-t log-density w.r.t. f_t derived analytically
# ══════════════════════════════════════════════════════════════════════════════
def gas_skewt_score(y_tm1, s2_tm1, nu, lam):
    """
    Scaled score of Hansen skew-t log-likelihood w.r.t. f_{t-1} = log(sigma^2_{t-1}).
    Returns score as a scalar analogous to GAS-t u_t.
    d log L_t / d f_{t-1} = (d log f_skewt(z)/d z) * (d z/d f) - 1/2
    where z = y/sigma, d z/d f = -z/2, log Jacobian contributes -1/2.
    So score = -1/2 + (d log f/d z)*(-z/2)
    We return 2*score + 1 = -(d log f/d z)*z  so it's mean-zero when model is correct.
    """
    c  = spgamma((nu+1)/2) / (np.sqrt(np.pi*(nu-2)) * spgamma(nu/2))
    a  = 4*lam*c*(nu-2)/(nu-1)
    b  = np.sqrt(1 + 3*lam**2 - a**2)
    z  = y_tm1 / np.sqrt(s2_tm1)
    if z < -a/b:
        w   = (b*z + a) / (1 - lam)
        dz  = b / (1 - lam)
    else:
        w   = (b*z + a) / (1 + lam)
        dz  = b / (1 + lam)
    # d log f / d z = -(nu+1)*w*dz / (nu-2 + w^2)
    dlogf_dz = -(nu+1)*w*dz / (nu-2 + w**2)
    # score w.r.t. f_t (the 2* factor and +1 normalize similarly to GAS-t u_t)
    return -(dlogf_dz * z) - 1   # zero-mean score analog

def gas_skewt_filter(params, y):
    omega, beta, alpha, nu, lam = params
    T  = len(y)
    f  = np.empty(T)
    s2 = np.empty(T)
    f[0]  = np.log(np.var(y))
    s2[0] = np.exp(f[0])
    for t in range(1, T):
        u     = gas_skewt_score(y[t-1], s2[t-1], nu, lam)
        f[t]  = omega + beta*f[t-1] + alpha*u
        s2[t] = np.clip(np.exp(f[t]), 1e-12, 1e6)
    return f, s2

def gas_skewt_negll(params, y):
    o, b, a, n, l = params
    if n <= 2.05 or abs(b) >= 0.9999 or a <= 0 or abs(l) >= 0.999:
        return 1e10
    f, s2 = gas_skewt_filter(params, y)
    z  = y / np.sqrt(s2)
    ll = skewt_logpdf(z, n, l) - 0.5*f
    return -np.sum(ll) if np.isfinite(ll.sum()) else 1e10

# ══════════════════════════════════════════════════════════════════════════════
# Model 6: GARCH-EVT (McNeil & Frey 2000)
# Step 1: fit GARCH-t; Step 2: GPD POT on left tail of z_t
# VaR/ES from GPD; parameters = GARCH params + GPD (xi, beta_gpd)
# ══════════════════════════════════════════════════════════════════════════════
def fit_garch_evt(y, threshold_pct=0.10):
    """
    Returns dict with garch_params, gpd_xi, gpd_scale, sigma path,
    and VaR/ES functions. threshold_pct = fraction of obs in left tail.
    """
    # Step 1: fit GARCH-t
    res_g = fit_model(y, 'GARCH')
    s2    = garch_filter(res_g['params'], y)
    sigma = np.sqrt(s2)
    z     = y / sigma

    # Step 2: GPD on left tail  (-z for the left tail)
    neg_z  = -z   # flip so we model the right tail of -z
    thresh = np.quantile(neg_z, 1 - threshold_pct)
    excesses = neg_z[neg_z > thresh] - thresh

    # Fit GPD via MLE
    def gpd_negll(p):
        xi, beta = p
        if beta <= 0:
            return 1e10
        if xi == 0:
            ll = -np.log(beta) - excesses/beta
        else:
            u = 1 + xi*excesses/beta
            if np.any(u <= 0):
                return 1e10
            ll = -np.log(beta) - (1/xi + 1)*np.log(u)
        return -np.sum(ll) if np.isfinite(ll.sum()) else 1e10

    r_gpd = minimize(gpd_negll, [0.1, np.std(excesses)], method='Nelder-Mead',
                     options={'maxiter':5000,'xatol':1e-7,'fatol':1e-7})
    xi, beta_gpd = r_gpd.x
    n_u = np.sum(neg_z > thresh)
    n   = len(neg_z)
    Fu  = 1 - n_u/n   # empirical CDF at threshold

    # Compute LL under GARCH-EVT for information criterion
    # LL of GARCH (parametric) + LL of non-tail (empirical, zero contribution) + GPD LL
    garch_ll   = -res_g['negll']
    tail_size  = n_u / n
    # Approximate total LL (standard in two-step EVT)
    total_ll   = garch_ll - n_u*np.log(beta_gpd)   # simplified
    if xi != 0:
        total_ll -= (1/xi + 1)*np.sum(np.log(1 + xi*excesses/beta_gpd))

    return {
        'garch_params': res_g['params'],
        'xi': xi, 'beta_gpd': beta_gpd,
        'thresh': thresh, 'Fu': Fu,
        'sigma': sigma, 'z': z,
        'n_params': 4 + 2,   # garch + gpd
        'negll': -total_ll if np.isfinite(total_ll) else 1e10,
        'model': 'GARCH-EVT'
    }

# ══════════════════════════════════════════════════════════════════════════════
# Generic multi-start MLE harness
# ══════════════════════════════════════════════════════════════════════════════
INITS = {
    'GARCH':    [[0.05, 0.05, 0.90, 5.0],
                 [0.02, 0.08, 0.88, 4.0],
                 [0.01, 0.06, 0.92, 7.0],
                 [0.03, 0.04, 0.93, 3.5],
                 [0.01, 0.05, 0.94, 10.0]],
    'GJR':     [[0.05, 0.03, 0.05, 0.88, 5.0],
                [0.02, 0.04, 0.08, 0.86, 4.0],
                [0.01, 0.03, 0.06, 0.90, 7.0],
                [0.03, 0.02, 0.07, 0.89, 3.5]],
    'EGARCH':  [[0.00, 0.10, -0.05, 0.97, 5.0],
                [0.00, 0.12, -0.08, 0.95, 4.0],
                [0.01, 0.08, -0.04, 0.96, 7.0],
                [0.00, 0.10, -0.06, 0.98, 3.5]],
    'GAS-t':   [[0.01, 0.97, 0.05, 5.0],
                [0.05, 0.92, 0.08, 4.0],
                [0.02, 0.95, 0.03, 7.0],
                [0.01, 0.98, 0.04, 3.0],
                [0.00, 0.96, 0.06, 4.5],
                [0.03, 0.90, 0.10, 6.0],
                [0.01, 0.95, 0.05, 10.0],
                [0.02, 0.93, 0.07, 8.0]],
    'GAS-skewt': [[0.01, 0.97, 0.05, 5.0, -0.10],
                  [0.05, 0.92, 0.08, 4.0, -0.15],
                  [0.02, 0.95, 0.03, 7.0, -0.10],
                  [0.01, 0.98, 0.04, 3.0, -0.05],
                  [0.00, 0.96, 0.06, 4.5, 0.10],
                  [0.03, 0.90, 0.10, 6.0, 0.05],
                  [0.01, 0.97, 0.05, 5.0, 0.0]],
}

NFUNCS = {
    'GARCH':    garch_negll,
    'GJR':      gjr_negll,
    'EGARCH':   egarch_negll,
    'GAS-t':    gas_t_negll,
    'GAS-skewt': gas_skewt_negll,
}

N_PARAMS = {'GARCH': 4, 'GJR': 5, 'EGARCH': 5, 'GAS-t': 4, 'GAS-skewt': 5}

def fit_model(y, model_name):
    nfunc = NFUNCS[model_name]
    inits = INITS[model_name]
    best, best_res = np.inf, None
    for init in inits:
        try:
            r = minimize(nfunc, init, args=(y,), method='Nelder-Mead',
                         options={'maxiter':25000,'xatol':1e-7,'fatol':1e-7})
            if r.fun < best and np.isfinite(r.fun):
                best, best_res = r.fun, r
        except Exception:
            pass
    if best_res is None:
        return None
    k   = N_PARAMS[model_name]
    T   = len(y)
    aic = 2*best + 2*k
    bic = 2*best + k*np.log(T)
    return {
        'model':   model_name,
        'params':  best_res.x,
        'negll':   best,
        'LL':      -best,
        'AIC':     aic,
        'BIC':     bic,
        'nparams': k,
        'T':       T,
    }

def get_sigma(result, y):
    """Extract conditional sigma path from a fitted result dict."""
    m = result['model']
    p = result['params']
    if m == 'GARCH':
        return np.sqrt(garch_filter(p, y))
    elif m == 'GJR':
        return np.sqrt(gjr_filter(p, y))
    elif m == 'EGARCH':
        _, s2 = egarch_filter(p, y)
        return np.sqrt(s2)
    elif m == 'GAS-t':
        _, s2 = gas_t_filter(p, y)
        return np.sqrt(s2)
    elif m == 'GAS-skewt':
        _, s2 = gas_skewt_filter(p, y)
        return np.sqrt(s2)
    return None

# ══════════════════════════════════════════════════════════════════════════════
# Quick sanity check: fit GAS-t on BTC Crypto era and compare to thesis numbers
# Expected: beta≈0.9925, alpha≈0.1395, nu≈2.154
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("Sanity check: GAS-t BTC Crypto era (should match thesis Table 4.1)...")
    y_btc = get_y('BTC', '2018-01-01', '2021-12-31')
    res   = fit_model(y_btc, 'GAS-t')
    o, b, a, n = res['params']
    print(f"  omega={o:.4f}  beta={b:.4f}  alpha={a:.4f}  nu={n:.4f}")
    print(f"  LL={res['LL']:.1f}  AIC={res['AIC']:.1f}")
    print(f"  Thesis: beta=0.9925 alpha=0.1395 nu=2.154")
    print()

    print("Sanity check: GAS-t NVDA Crypto era...")
    y_nvda = get_y('NVDA', '2018-01-01', '2021-12-31')
    res2   = fit_model(y_nvda, 'GAS-t')
    o, b, a, n = res2['params']
    print(f"  omega={o:.4f}  beta={b:.4f}  alpha={a:.4f}  nu={n:.4f}")
    print(f"  Thesis: beta=0.9914 alpha=0.0926 nu=2.352")
    print()

    print("Quick test: GARCH-t on BTC Crypto...")
    res3 = fit_model(y_btc, 'GARCH')
    o, a, b, n = res3['params']
    print(f"  omega={o:.4f}  alpha={a:.4f}  beta={b:.4f}  nu={n:.4f}")
    print(f"  LL={res3['LL']:.1f}  AIC={res3['AIC']:.1f}")
    print()

    print("Quick test: GAS-skewt on BTC Crypto...")
    res4 = fit_model(y_btc, 'GAS-skewt')
    o, b, a, n, l = res4['params']
    print(f"  omega={o:.4f}  beta={b:.4f}  alpha={a:.4f}  nu={n:.4f}  lambda={l:.4f}")
    print(f"  LL={res4['LL']:.1f}  AIC={res4['AIC']:.1f}")
    print()

    print("Quick test: GJR-GARCH-t on BTC Crypto...")
    res5 = fit_model(y_btc, 'GJR')
    o, a, g, b, n = res5['params']
    print(f"  omega={o:.4f}  alpha={a:.4f}  gamma={g:.4f}  beta={b:.4f}  nu={n:.4f}")
    print()
