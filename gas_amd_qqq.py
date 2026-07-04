import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.optimize import minimize
import ruptures as rpt
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = r'C:\Users\andre\Documents\Bachelor_Thesis\Data\Unified_Market_Data_BTC_2018_2025.csv'
raw = pd.read_csv(DATA_PATH)
raw['DateTime'] = pd.to_datetime(raw['DateTime'])
raw = raw.sort_values(['Symbol', 'DateTime']).reset_index(drop=True)
raw['Log_Return'] = raw.groupby('Symbol')['VWAP'].transform(
    lambda x: np.log(x / x.shift(1)))
df = raw.dropna(subset=['Log_Return']).copy()

ASSETS = ['AMD', 'QQQ']
ERAS = [('Crypto', '2018-01-01', '2021-12-31'),
        ('AI',     '2022-01-01', '2025-12-31')]


def gas_t_filter(params, y):
    omega, beta, alpha, nu = params
    T = len(y)
    f = np.empty(T)
    s2 = np.empty(T)
    f[0] = np.log(np.var(y))
    s2[0] = np.exp(f[0])
    for t in range(1, T):
        u = (nu + 1) * y[t-1]**2 / ((nu - 2) * s2[t-1] + y[t-1]**2) - 1
        f[t] = omega + beta * f[t-1] + alpha * u
        s2[t] = np.clip(np.exp(f[t]), 1e-12, 1e6)
    return f, s2


def neg_ll(params, y):
    o, b, a, n = params
    if n <= 2.05 or abs(b) >= 0.9999 or a <= 0:
        return 1e10
    f, s2 = gas_t_filter(params, y)
    ll = (gammaln((n + 1) / 2) - gammaln(n / 2)
          - 0.5 * np.log(np.pi * (n - 2))
          - 0.5 * f
          - 0.5 * (n + 1) * np.log(1 + y**2 / ((n - 2) * s2)))
    return -np.sum(ll) if np.isfinite(ll.sum()) else 1e10


def fit_gas(y):
    best, res = np.inf, None
    # More starting points for robustness, especially for AMD
    inits = [[0.01, 0.97, 0.05, 5.0],
             [0.05, 0.92, 0.08, 4.0],
             [0.02, 0.95, 0.03, 7.0],
             [0.01, 0.98, 0.04, 3.0],
             [0.00, 0.96, 0.06, 4.5],
             [0.03, 0.90, 0.10, 6.0],
             [0.01, 0.95, 0.05, 10.0],
             [0.02, 0.93, 0.07, 8.0]]
    for init in inits:
        try:
            r = minimize(neg_ll, init, args=(y,), method='Nelder-Mead',
                         options={'maxiter': 20000, 'xatol': 1e-7, 'fatol': 1e-7})
            if r.fun < best:
                best, res = r.fun, r
        except Exception as e:
            print(f'    [init {init} failed: {e}]')
    return res


print('=' * 65)
print('GAS-t BY ERA — AMD and QQQ')
print('=' * 65)
print(f'  {"":5s}  {"Era":10s}  {"beta":>8}  {"alpha":>8}  {"nu":>8}  {"bars":>6}')
print('  ' + '-' * 52)

era_results = {}
for sym in ASSETS:
    for era_name, s, e in ERAS:
        mask = ((df['Symbol'] == sym)
                & (df['DateTime'] >= s)
                & (df['DateTime'] <= e))
        y = df.loc[mask, 'Log_Return'].values * 100
        print(f'  Fitting {sym} {era_name} ({len(y)} bars)...', flush=True)
        res = fit_gas(y)
        o, b, a, n = res.x
        flag = '  <<< near boundary' if n < 2.5 else ''
        print(f'  {sym:5s}  {era_name:10s}  {b:8.4f}  {a:8.4f}  {n:8.3f}  {len(y):6d}{flag}')
        era_results[(sym, era_name)] = res.x
    print()

print()
print('=== nu SHIFT SUMMARY ===')
print(f'  {"Asset":5s}  {"nu Crypto":>12}  {"nu AI":>10}  {"Change":>10}')
print('  ' + '-' * 45)
for sym in ASSETS:
    nu_c = era_results[(sym, 'Crypto')][3]
    nu_a = era_results[(sym, 'AI')][3]
    arrow = 'heavier' if nu_a < nu_c else 'lighter'
    print(f'  {sym:5s}  {nu_c:12.3f}  {nu_a:10.3f}  {nu_a-nu_c:+10.3f}  ({arrow})')

print()
print('=' * 65)
print('STRUCTURAL BREAKS on |log-returns| (ruptures)')
print('=' * 65)

for sym in ['BTC', 'NVDA', 'AMD']:
    sub = df[df['Symbol'] == sym].sort_values('DateTime').reset_index(drop=True)
    signal = np.abs(sub['Log_Return'].values * 100).reshape(-1, 1)

    algo_pelt = rpt.Pelt(model='rbf', min_size=500).fit(signal)
    idx_pelt = algo_pelt.predict(pen=30)
    dates_pelt = [str(sub['DateTime'].iloc[min(i, len(sub)-1)].date())
                  for i in idx_pelt[:-1]]

    algo_binseg = rpt.Binseg(model='rbf', min_size=500).fit(signal)
    idx_binseg = algo_binseg.predict(n_bkps=2)
    dates_binseg = [str(sub['DateTime'].iloc[min(i, len(sub)-1)].date())
                    for i in idx_binseg[:-1]]

    print(f'  {sym}:')
    print(f'    PELT (auto)  : {dates_pelt}')
    print(f'    BinSeg (n=2) : {dates_binseg}')
    print()
