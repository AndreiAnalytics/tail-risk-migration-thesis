"""
Diagnostics: VaR/ES computation, backtests (Kupiec, Christoffersen, Acerbi-Szekely,
McNeil-Frey), QQ-fit plots, profile-likelihood CIs.
Imported by the notebook horse-race cells.
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln, gamma as spgamma
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt

# ── Expected Shortfall from model parameters ─────────────────────────────────

def compute_var_es_t(sigma, nu, p=0.05):
    """
    One-sided left-tail VaR and ES for Y ~ t(0, sigma, nu).
    Returns (VaR, ES) as positive numbers (loss).
    """
    q   = stats.t.ppf(p, df=nu)          # negative quantile
    var = -sigma * q                       # positive loss
    pdf = stats.t.pdf(q, df=nu)
    es  = sigma * (pdf / p) * (nu + q**2) / (nu - 1)
    return var, es

def compute_var_es_skewt(sigma, nu, lam, p=0.05):
    """
    Left-tail VaR and ES for Hansen skewed-t via numerical integration.
    Returns (VaR, ES) as positive numbers.
    """
    # CDF inversion for VaR
    from scipy.optimize import brentq
    from horserace import skewt_logpdf

    def skewt_cdf_minus_p(z):
        # Integrate from -inf to z numerically
        # Use coarse grid for speed
        zs  = np.linspace(-20, z, 2000)
        pdf = np.exp(skewt_logpdf(zs, nu, lam))
        return np.trapz(pdf, zs) - p

    try:
        q   = brentq(skewt_cdf_minus_p, -20, 0, xtol=1e-5)
    except ValueError:
        q   = stats.t.ppf(p, df=nu)   # fallback

    var = -sigma * q

    # ES: E[-Y | Y < VaR] = sigma * E[-Z | Z < q]
    zs  = np.linspace(-20, q, 2000)
    from horserace import skewt_logpdf
    pdf = np.exp(skewt_logpdf(zs, nu, lam))
    # E[Z | Z < q] = integral(z*f(z))dz / p
    cdf_q = np.trapz(pdf, zs)
    if cdf_q < 1e-10:
        cdf_q = p
    e_z_tail = np.trapz(zs * pdf, zs) / cdf_q
    es = sigma * (-e_z_tail)
    return var, es

def compute_var_es_evt(sigma, z, xi, beta_gpd, thresh, Fu, p=0.05):
    """
    VaR and ES from GARCH-EVT at level p.
    sigma: array, z: standardized residuals array, for current period use last values.
    Returns time-varying arrays.
    """
    # For each t, VaR_t = sigma_t * VaR_z where VaR_z is from EVT
    # Tail quantile from GPD: q_u + beta/xi * ((p/F_u)^{-xi} - 1)  if xi != 0
    # Here p < (1-Fu) since we're in the left tail
    p_adj = p / (1 - Fu)   # prob of exceedance given above threshold
    if abs(xi) < 1e-10:
        q_z = thresh + beta_gpd * np.log(p_adj)
    else:
        q_z = thresh + (beta_gpd / xi) * (p_adj**(-xi) - 1)
    # VaR_t (positive loss, left tail)
    var = sigma * q_z       # q_z is negative since left tail

    # ES from GPD: ES_z = (q_z + beta_gpd - xi*thresh) / (1 - xi)
    if xi < 1:
        es_z = (q_z + beta_gpd - xi*thresh) / (1 - xi)
    else:
        es_z = q_z  # fallback
    es = sigma * es_z
    return -var, -es    # make positive losses

# ── QQ plot of fitted model ───────────────────────────────────────────────────

def qq_plot_fitted(z_resid, model_name, nu, lam=None,
                   ax=None, title=None, asset='', era=''):
    """
    QQ plot of standardized residuals z = y/sigma against the fitted distribution.
    z_resid: array of standardized residuals (should have mean≈0, var≈1)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))

    n  = len(z_resid)
    zs = np.sort(z_resid)
    # Theoretical quantiles
    probs = (np.arange(1, n+1) - 0.5) / n
    if lam is not None and abs(lam) > 1e-4:
        from horserace import skewt_logpdf
        # invert CDF numerically for skew-t
        # pre-compute CDF grid
        zgrid  = np.linspace(-20, 20, 5000)
        pdfg   = np.exp(skewt_logpdf(zgrid, nu, lam))
        cdfg   = np.cumsum(pdfg) * (zgrid[1]-zgrid[0])
        cdfg  /= cdfg[-1]
        theor  = np.interp(probs, cdfg, zgrid)
    else:
        theor  = stats.t.ppf(probs, df=nu)

    ax.scatter(theor, zs, s=0.5, alpha=0.4, color='steelblue')
    lo = min(theor[0],   zs[0])
    hi = max(theor[-1],  zs[-1])
    ax.plot([lo, hi], [lo, hi], 'r-', linewidth=1.0)
    ax.set_xlabel('Theoretical quantiles')
    ax.set_ylabel('Sample quantiles')
    ax.set_title(title or f'{asset} {era} — {model_name} fitted QQ')
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)

    # Annotate with skewness and kurtosis of z_resid
    sk = pd.Series(z_resid).skew()
    ku = pd.Series(z_resid).kurt()
    ax.text(0.05, 0.95, f'skew={sk:.3f}\nexc.kurt={ku:.2f}',
            transform=ax.transAxes, fontsize=8, va='top',
            bbox=dict(facecolor='white', alpha=0.7))
    return ax

def pit_histogram(z_resid, nu, lam=None, ax=None, title=''):
    """Histogram of PIT values (should be ~Uniform[0,1] if model correct)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 3))
    if lam is not None and abs(lam) > 1e-4:
        from horserace import skewt_logpdf
        zgrid = np.linspace(-20, 20, 5000)
        pdfg  = np.exp(skewt_logpdf(zgrid, nu, lam))
        cdfg  = np.cumsum(pdfg) * (zgrid[1]-zgrid[0])
        cdfg /= cdfg[-1]
        pit   = np.interp(z_resid, zgrid, cdfg)
    else:
        pit = stats.t.cdf(z_resid, df=nu)
    ax.hist(pit, bins=30, density=True, color='steelblue', alpha=0.7, edgecolor='white')
    ax.axhline(1.0, color='red', linewidth=1, linestyle='--', label='Uniform')
    ax.set_xlim(0, 1)
    ax.set_xlabel('PIT value')
    ax.set_title(title or 'PIT histogram')
    ax.legend(fontsize=8)
    return ax, pit

# ── Kupiec (1995) unconditional-coverage LR test ─────────────────────────────

def kupiec_test(violations, T, p):
    """
    violations: boolean array (True = VaR violated)
    T: total observations
    p: nominal coverage level (e.g. 0.05 for 5% VaR)
    Returns (LR statistic, p-value, violation_rate)
    """
    n1  = np.sum(violations)
    n0  = T - n1
    pi_hat = n1 / T
    if pi_hat == 0 or pi_hat == 1:
        return 0.0, 1.0, pi_hat
    # LR = -2*(log L_0 - log L_1)
    ll0 = n1*np.log(p) + n0*np.log(1-p)
    ll1 = n1*np.log(pi_hat) + n0*np.log(1-pi_hat)
    lr  = -2*(ll0 - ll1)
    pval = 1 - stats.chi2.cdf(lr, df=1)
    return lr, pval, pi_hat

# ── Christoffersen (1998) conditional-coverage test ──────────────────────────

def christoffersen_test(violations, T, p):
    """Returns (LR_ind, p_ind, LR_cc, p_cc, violation_rate)"""
    v   = violations.astype(int)
    n00 = np.sum((v[:-1]==0) & (v[1:]==0))
    n01 = np.sum((v[:-1]==0) & (v[1:]==1))
    n10 = np.sum((v[:-1]==1) & (v[1:]==0))
    n11 = np.sum((v[:-1]==1) & (v[1:]==1))
    pi01 = n01/(n00+n01) if (n00+n01) > 0 else p
    pi11 = n11/(n10+n11) if (n10+n11) > 0 else p
    pi_u = (n01+n11) / T   # unconditional hit rate
    if pi01 == 0 or pi11 == 0 or pi_u == 0 or pi_u == 1:
        return 0, 1, 0, 1, pi_u
    # LR_ind
    ll_ind0 = (n00+n10)*np.log(1-pi_u) + (n01+n11)*np.log(pi_u)
    ll_ind1 = n00*np.log(1-pi01) + n01*np.log(pi01) + \
              n10*np.log(1-pi11) + n11*np.log(pi11)
    lr_ind  = -2*(ll_ind0 - ll_ind1)
    p_ind   = 1 - stats.chi2.cdf(lr_ind, df=1)
    # LR_cc
    n1  = n01+n11
    n0  = T - n1
    if pi_u == 0 or pi_u == 1:
        return lr_ind, p_ind, 0, 1, pi_u
    ll0 = n1*np.log(p) + n0*np.log(1-p)
    ll1 = n1*np.log(pi_u) + n0*np.log(1-pi_u)
    ll2 = n00*np.log(1-pi01) + n01*np.log(pi01) + \
          n10*np.log(1-pi11) + n11*np.log(pi11)
    lr_cc = -2*(ll0 - ll2)
    p_cc  = 1 - stats.chi2.cdf(lr_cc, df=2)
    return lr_ind, p_ind, lr_cc, p_cc, pi_u

# ── McNeil-Frey (2000) exceedance residuals test ─────────────────────────────

def mcneil_frey_test(y, var_series, es_series, n_bootstrap=1000, seed=42):
    """
    Test H0: E[y_t/ES_t - 1 | y_t < -VaR_t] = 0.
    Returns (t-stat, p-value) via bootstrap.
    """
    rng = np.random.default_rng(seed)
    exceedance_mask = y < -var_series
    n_exc = exceedance_mask.sum()
    if n_exc < 5:
        return np.nan, np.nan
    xi = y[exceedance_mask] / es_series[exceedance_mask] - 1
    t_obs = xi.mean() / (xi.std() / np.sqrt(n_exc))

    # Bootstrap distribution under H0 (resample exceedances)
    t_boot = np.zeros(n_bootstrap)
    for i in range(n_bootstrap):
        xi_b = rng.choice(xi, size=n_exc, replace=True)
        t_boot[i] = xi_b.mean() / (xi_b.std() / np.sqrt(n_exc))
    p_val = np.mean(t_boot < t_obs)   # one-sided: reject when t_obs << 0
    return t_obs, p_val

# ── Acerbi-Szekely (2014) Z2 test (simulation-based) ─────────────────────────

def acerbi_szekely_z2(y, es_series, var_series, p=0.05, n_sim=2000, seed=42):
    """
    Z2 = (1/n) * sum_{t: y_t < -VaR_t} (y_t / ES_t) + 1
    Under H0 (correctly specified ES), Z2 ~ 0.
    Returns (Z2_obs, p_value) via simulation under H0 using observed ES.
    """
    rng   = np.random.default_rng(seed)
    T     = len(y)
    mask  = y < -var_series
    n_exc = mask.sum()
    if n_exc == 0:
        return np.nan, np.nan

    z2_obs = (y[mask] / es_series[mask]).sum() / T + 1

    # Simulation: under H0, E[y_t * I(y_t < -VaR_t)] / ES_t ≈ -p
    # We use the observed ES series as the "true" ES (iid approximation)
    z2_sim = np.zeros(n_sim)
    for i in range(n_sim):
        # Simulate t-distributed draws scaled by ES (approximation)
        u_t = rng.standard_normal(T)
        # Simple iid resample of observed returns under H0
        y_sim  = rng.choice(y, size=T, replace=True)
        mask_s = y_sim < -var_series
        if mask_s.sum() == 0:
            z2_sim[i] = 0
        else:
            z2_sim[i] = (y_sim[mask_s] / es_series[mask_s]).sum() / T + 1

    p_val = np.mean(z2_sim < z2_obs)   # reject when Z2 << 0
    return z2_obs, p_val

# ── Profile-likelihood CI for nu ─────────────────────────────────────────────

def profile_ci_nu(y, negll_func, mle_params, param_idx=3,
                  conf=0.95, n_grid=40):
    """
    Profile likelihood CI for the parameter at param_idx (default=nu for GAS-t).
    Returns (lo, hi) at the given confidence level.
    chi2_threshold = chi2(1).ppf(conf) / 2
    """
    threshold = stats.chi2.ppf(conf, df=1) / 2
    ll_star   = negll_func(mle_params, y)

    nu_mle = mle_params[param_idx]
    # Grid: search from near lower bound to plausible upper
    nu_lo = max(2.06, nu_mle - 2.0)
    nu_hi = nu_mle + 5.0

    def profile_negll(nu_fixed):
        # Optimize over all other params
        init = list(mle_params)
        init.pop(param_idx)
        def obj(p):
            full = list(p)
            full.insert(param_idx, nu_fixed)
            return negll_func(np.array(full), y)
        r = minimize(obj, init, method='Nelder-Mead',
                     options={'maxiter':10000,'xatol':1e-6,'fatol':1e-6})
        return r.fun

    # Scan lower bound
    ci_lo = nu_lo
    for nu_test in np.linspace(nu_lo, nu_mle, n_grid):
        pll = profile_negll(nu_test)
        if pll - ll_star <= threshold:
            ci_lo = nu_test
            break

    # Scan upper bound
    ci_hi = nu_hi
    for nu_test in np.linspace(nu_mle, nu_hi, n_grid)[::-1]:
        pll = profile_negll(nu_test)
        if pll - ll_star <= threshold:
            ci_hi = nu_test
            break

    return ci_lo, ci_hi

# ── Hessian-based standard errors ────────────────────────────────────────────

def hessian_ses(negll_func, params, y, eps=1e-4):
    """
    Returns standard errors via numerical Hessian inversion.
    Falls back to NaN if matrix is not PD.
    """
    try:
        from statsmodels.tools.numdiff import approx_hess
        H   = approx_hess(params, negll_func, args=(y,), epsilon=eps)
        cov = np.linalg.inv(H)
        # Clip negative diagonal (numerical errors)
        diag = np.diag(cov)
        ses  = np.where(diag > 0, np.sqrt(diag), np.nan)
        return ses, cov
    except Exception:
        return np.full(len(params), np.nan), None
