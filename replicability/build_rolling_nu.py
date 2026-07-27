"""Generate Data/rolling_nu_series.csv: the rolling one-year GAS-t(mu) tail
parameter used by the allegiance figure and the sup-F break test in
03_empirical_summary.ipynb. One-year windows stepped monthly, each fit warm-
started from the previous window. Slower than the rest of the package (a few
hundred fits); the output ships precomputed so the notebook need not rerun it."""

import os
import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize
from scipy.special import gammaln

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'Data', 'Unified_Market_Data_BTC_2018_2025.csv')
OUT_PATH = os.path.join(BASE_DIR, 'Data', 'rolling_nu_series.csv')

ASSETS = ['BTC', 'NVDA', 'AMD', 'QQQ']
ROLL_WINDOW_DAYS = 365
ROLL_STEP_DAYS = 30
MIN_OBS = 200


@njit(cache=True)
def _gas_filter(mu, omega, beta, alpha, nu, y):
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
        s2[t] = min(max(np.exp(f[t]), 1e-12), 1e6)
    return f, s2


def neg_loglik(params, y):
    mu, omega, beta, alpha, nu = params
    if nu <= 2.05 or abs(beta) >= 0.9999 or alpha <= 0:
        return 1e10
    eps = y - mu
    f, s2 = _gas_filter(mu, omega, beta, alpha, nu, y)
    ll = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
          - 0.5 * f - 0.5 * (nu + 1) * np.log(1 + eps ** 2 / ((nu - 2) * s2)))
    return -np.sum(ll) if np.isfinite(ll.sum()) else 1e10


def main():
    raw = pd.read_csv(DATA_PATH)
    raw['DateTime'] = pd.to_datetime(raw['DateTime'])
    raw = raw.sort_values(['Symbol', 'DateTime']).reset_index(drop=True)
    raw['Log_Return'] = raw.groupby('Symbol')['VWAP'].transform(lambda x: np.log(x / x.shift(1)))
    df = raw.dropna(subset=['Log_Return']).copy()

    _gas_filter(0.0, 0.01, 0.95, 0.05, 4.0, np.random.randn(50))

    rows = []
    for sym in ASSETS:
        sym_df = df[df['Symbol'] == sym]
        rets = sym_df['Log_Return'].values * 100
        dt = sym_df['DateTime'].reset_index(drop=True)
        x_warm = [float(np.mean(rets)), 0.01, 0.96, 0.04, 3.0]
        win_start = dt.min()
        n = 0
        while win_start + pd.Timedelta(days=ROLL_WINDOW_DAYS) <= dt.max():
            win_end = win_start + pd.Timedelta(days=ROLL_WINDOW_DAYS)
            mask = (dt >= win_start) & (dt < win_end)
            y_win = rets[mask.values]
            if len(y_win) >= MIN_OBS:
                res = minimize(neg_loglik, x_warm, args=(y_win,), method='Nelder-Mead',
                               options={'maxiter': 20000, 'xatol': 1e-7, 'fatol': 1e-7})
                if res.fun < 1e9:
                    nu_w = max(2.05, min(res.x[4], 30.0))
                    mid = win_start + pd.Timedelta(days=ROLL_WINDOW_DAYS // 2)
                    rows.append({'symbol': sym, 'window_mid': mid, 'nu': float(nu_w)})
                    x_warm = list(res.x)
                    n += 1
            win_start += pd.Timedelta(days=ROLL_STEP_DAYS)
        print(f'{sym}: {n} windows')

    pd.DataFrame(rows).to_csv(OUT_PATH, index=False)
    print('Saved', OUT_PATH)


if __name__ == '__main__':
    main()
