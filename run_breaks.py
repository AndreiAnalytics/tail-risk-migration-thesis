import numpy as np
import pandas as pd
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

print('=' * 65)
print('STRUCTURAL BREAKS on |log-returns| (Bai-Perron via ruptures)')
print('=' * 65)

for sym in ['BTC', 'NVDA', 'AMD']:
    sub = df[df['Symbol'] == sym].sort_values('DateTime').reset_index(drop=True)
    signal = np.abs(sub['Log_Return'].values * 100).reshape(-1, 1)
    print(f'  {sym}: fitting...', flush=True)

    algo_pelt = rpt.Pelt(model='l2', min_size=500).fit(signal)
    idx_pelt = algo_pelt.predict(pen=50)
    dates_pelt = [str(sub['DateTime'].iloc[min(i, len(sub)-1)].date())
                  for i in idx_pelt[:-1]]

    algo_binseg = rpt.Binseg(model='l2', min_size=500).fit(signal)
    idx_binseg = algo_binseg.predict(n_bkps=2)
    dates_binseg = [str(sub['DateTime'].iloc[min(i, len(sub)-1)].date())
                    for i in idx_binseg[:-1]]

    print(f'  {sym}:')
    print(f'    PELT (auto)  : {dates_pelt}')
    print(f'    BinSeg (n=2) : {dates_binseg}')
    print()
