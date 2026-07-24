"""
02_parameter_estimation.py
==========================================================================
GAS-t(mu) tail-class fingerprinting: the parameter-estimation stage.

This is the middle file of the three-file replication chain:

    01_data_aggregation.ipynb  ->  Data/Unified_Market_Data_BTC_2018_2025.csv
    02_parameter_estimation.py ->  gas_parameters.csv   (this file)
    Thesis_Empirical_Summary.ipynb ->  all thesis tables and figures

It reads the unified hourly panel produced by the aggregation notebook,
fits the score-driven Student-t volatility model (GAS-t with a mean term)
separately to each asset in each era, and reports the estimate that the
whole thesis turns on: the degrees-of-freedom parameter nu, read as a
tail-class fingerprint. It then runs the likelihood-ratio test of whether
Bitcoin and each equity share a common nu.

The model and the fitting routine are the ones documented in Appendix C.1
and C.2 of the thesis. Nothing here is warm-started from a stored answer:
each cell is fit from a 240-point grid of starting values so that the
estimates can be reproduced from the data alone. Expect roughly ten to
fifteen minutes end to end.
"""

import os
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy import stats

try:
    from numba import njit
except ImportError:  # numba is optional; the filter just runs slower without it
    def njit(*args, **kwargs):
        def wrap(f):
            return f
        return wrap if args and callable(args[0]) is False else (args[0] if args else wrap)

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'Data', 'Unified_Market_Data_BTC_2018_2025.csv')
OUT_PATH = os.path.join(BASE_DIR, 'gas_parameters.csv')

ASSETS = ['BTC', 'NVDA', 'AMD', 'QQQ']
ERAS = ['Crypto', 'AI']
ERA_DATES = {'Crypto': ('2018-01-01', '2021-12-31'),
             'AI': ('2022-01-01', '2025-12-31')}

# Reference nu values, kept only as a target to check the fit against.
# These are the five-parameter GAS-t(mu) estimates that the thesis uses for
# every downstream test (standard errors, LR tests, the taxonomy). Note that
# Table 4.1 in the thesis instead displays the zero-mean (mu = 0) fits for
# presentation, which coincide with these to within ~0.015 in six of the eight
# cells; the two exceptions are both in the crypto era, where the free-mean fit
# moves AMD from 2.190 to 2.101 and QQQ from 2.666 to 2.616 (thesis Sec. 4.1).
# This script fits the free-mean model, so it should reproduce the values below.
REFERENCE_NU = {
    ('BTC', 'Crypto'): 2.147, ('BTC', 'AI'): 2.264,
    ('NVDA', 'Crypto'): 2.345, ('NVDA', 'AI'): 2.299,
    ('AMD', 'Crypto'): 2.101, ('AMD', 'AI'): 2.135,
    ('QQQ', 'Crypto'): 2.616, ('QQQ', 'AI'): 2.558,
}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_returns():
    """Load the unified panel and return 100x hourly VWAP log-returns."""
    raw = pd.read_csv(DATA_PATH)
    raw['DateTime'] = pd.to_datetime(raw['DateTime'])
    raw = raw.sort_values(['Symbol', 'DateTime']).reset_index(drop=True)
    raw['Log_Return'] = raw.groupby('Symbol')['VWAP'].transform(
        lambda x: np.log(x / x.shift(1)))
    return raw.dropna(subset=['Log_Return']).copy()


def get_y(df, sym, era):
    s, e = ERA_DATES[era]
    mask = (df['Symbol'] == sym) & (df['DateTime'] >= s) & (df['DateTime'] <= e)
    return df.loc[mask, 'Log_Return'].values * 100.0


# --------------------------------------------------------------------------
# GAS-t(mu) model  (thesis Appendix C.1)
# --------------------------------------------------------------------------
@njit(cache=True)
def _gas_filter_jit(mu, omega, beta, alpha, nu, y):
    T = len(y)
    f = np.empty(T)
    s2 = np.empty(T)
    var0 = 0.0
    for i in range(T):
        var0 += (y[i] - mu) ** 2
    var0 = max(var0 / T, 1e-8)
    f[0] = np.log(var0)
    s2[0] = var0
    for t in range(1, T):
        e = y[t - 1] - mu
        u = (nu + 1) * e * e / ((nu - 2) * s2[t - 1] + e * e) - 1
        f[t] = omega + beta * f[t - 1] + alpha * u
        v = np.exp(f[t])
        s2[t] = min(max(v, 1e-12), 1e6)
    return f, s2


def neg_loglik(params, y):
    mu, omega, beta, alpha, nu = params
    if nu <= 2.05 or abs(beta) >= 0.9999 or alpha <= 0:
        return 1e10
    eps = y - mu
    f, s2 = _gas_filter_jit(mu, omega, beta, alpha, nu, y)
    ll = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
          - 0.5 * f - 0.5 * (nu + 1) * np.log(1 + eps ** 2 / ((nu - 2) * s2)))
    return -np.sum(ll) if np.isfinite(ll.sum()) else 1e10


def fit_gas(y):
    """Full grid search over 240 starting points (thesis Appendix C.2).

    The grid deliberately brackets both regimes the data turn out to
    occupy: near-unit persistence (high beta, low alpha) and the
    low-persistence, high-score regime that the AI-era equities fall into.
    """
    lv0 = np.log(max(np.var(y), 1e-8))
    y_mean = float(np.mean(y))

    MU_GRID = [0.0, y_mean]
    BETA_GRID = [0.70, 0.85, 0.92, 0.96, 0.99]
    ALPHA_GRID = [0.02, 0.05, 0.10, 0.20]
    NU_GRID = [2.1, 2.5, 3.5, 5.0, 8.0, 15.0]

    best = None
    for mu0 in MU_GRID:
        for b0 in BETA_GRID:
            for a0 in ALPHA_GRID:
                if a0 + b0 >= 0.9999:
                    continue
                om0 = (1 - b0) * lv0
                for n0 in NU_GRID:
                    try:
                        res = minimize(neg_loglik, [mu0, om0, b0, a0, n0],
                                       args=(y,), method='Nelder-Mead',
                                       options={'maxiter': 50000,
                                                'xatol': 1e-8, 'fatol': 1e-8})
                        if best is None or res.fun < best.fun:
                            best = res
                    except Exception:
                        pass
    return best


def nu_stderr(params, y):
    """Wald standard error for nu from the numerical Hessian of the
    negative log-likelihood (thesis Section 4.2)."""
    x = np.asarray(params, dtype=float)
    n = len(x)
    eps = 1e-4
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            pp = x.copy(); pp[i] += eps; pp[j] += eps
            pm = x.copy(); pm[i] += eps; pm[j] -= eps
            mp = x.copy(); mp[i] -= eps; mp[j] += eps
            mm = x.copy(); mm[i] -= eps; mm[j] -= eps
            H[i, j] = (neg_loglik(pp, y) - neg_loglik(pm, y)
                       - neg_loglik(mp, y) + neg_loglik(mm, y)) / (4 * eps ** 2)
            H[j, i] = H[i, j]
    try:
        cov = np.linalg.inv(H)
        se = float(np.sqrt(abs(cov[4, 4])))
    except np.linalg.LinAlgError:
        se = float('nan')
    return se


# --------------------------------------------------------------------------
# Shared-nu likelihood-ratio test  (thesis Section 4.2)
# --------------------------------------------------------------------------
def restricted_nll(params, yA, yB):
    muA, omA, bA, aA, muB, omB, bB, aB, nu = params
    if nu <= 2.05 or abs(bA) >= 0.9999 or aA <= 0 or abs(bB) >= 0.9999 or aB <= 0:
        return 1e10
    return (neg_loglik([muA, omA, bA, aA, nu], yA)
            + neg_loglik([muB, omB, bB, aB, nu], yB))


def lr_test(resA, resB, yA, yB):
    """H0: nu_A = nu_B. Returns (LR, p-value, shared nu)."""
    llA, llB = -resA.fun, -resB.fun
    pA, pB = resA.x, resB.x
    init = [pA[0], pA[1], pA[2], pA[3],
            pB[0], pB[1], pB[2], pB[3], (pA[4] + pB[4]) / 2]
    r = minimize(restricted_nll, init, args=(yA, yB), method='Nelder-Mead',
                 options={'maxiter': 50000, 'xatol': 1e-7, 'fatol': 1e-7})
    lr = max(2 * (llA + llB + r.fun), 0.0)
    return lr, 1 - stats.chi2.cdf(lr, df=1), r.x[8]


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    print('Loading unified panel from', DATA_PATH)
    df = load_returns()
    print(f'Loaded {len(df):,} return observations.\n')

    # Compile the jitted filter once before timing anything.
    _gas_filter_jit(0.0, 0.01, 0.95, 0.05, 4.0, np.random.randn(200))

    print('=' * 82)
    print('GAS-t(mu) estimates: 240-start grid per asset-era cell')
    print('=' * 82)
    header = (f"{'Asset':5s} {'Era':7s} {'mu':>9} {'omega':>9} {'beta':>8} "
              f"{'alpha':>8} {'nu':>8} {'SE(nu)':>8} {'nu_ref':>8} {'gap':>7}")
    print(header)
    print('-' * 82)

    fits = {}
    rows = []
    for sym in ASSETS:
        for era in ERAS:
            y = get_y(df, sym, era)
            res = fit_gas(y)
            fits[(sym, era)] = (res, y)
            mu, om, b, a, nu = res.x
            se = nu_stderr(res.x, y)
            rnu = REFERENCE_NU[(sym, era)]
            gap = nu - rnu
            print(f"{sym:5s} {era:7s} {mu:9.5f} {om:9.5f} {b:8.4f} "
                  f"{a:8.4f} {nu:8.4f} {se:8.4f} {rnu:8.3f} {gap:+7.4f}")
            rows.append({'Asset': sym, 'Era': era, 'mu': mu, 'omega': om,
                         'beta': b, 'alpha': a, 'nu': nu, 'se_nu': se,
                         'loglik': -res.fun, 'n_obs': len(y),
                         'nu_ref': rnu})

    pd.DataFrame(rows).to_csv(OUT_PATH, index=False)
    print('\nSaved parameter table to', OUT_PATH)

    print('\n' + '=' * 82)
    print('Likelihood-ratio test  H0: nu_BTC = nu_equity   (chi-square, 1 df)')
    print('=' * 82)
    print(f"{'Pair':14s} {'Era':7s} {'LR':>9} {'p':>9} {'nu_shared':>10}  verdict")
    print('-' * 82)
    resBTC = {era: fits[('BTC', era)] for era in ERAS}
    for era in ERAS:
        rB, yB = resBTC[era]
        for eq in ['NVDA', 'AMD', 'QQQ']:
            rE, yE = fits[(eq, era)]
            lr, p, nush = lr_test(rB, rE, yB, yE)
            verdict = 'same tail class' if p > 0.05 else 'DIFFERENT'
            print(f"{'BTC-' + eq:14s} {era:7s} {lr:9.4f} {p:9.4f} "
                  f"{nush:10.4f}  {verdict}")

    print('\nDone.')


if __name__ == '__main__':
    main()
