"""Generate the three Chapter 3 descriptive figures from the unified panel:
the NVDA split back-adjustment before/after pair, the pairwise equity return
correlation matrices by era, and the annotated VWAP price paths. Writes into
figures/. The Chapter 4 figures are produced by 03_empirical_summary.ipynb."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'Data', 'Unified_Market_Data_BTC_2018_2025.csv')
FIG_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

ERA_SPLIT = pd.Timestamp('2022-01-01')
SPLIT_10 = pd.Timestamp('2024-06-10')   # NVDA 10-for-1
SPLIT_4 = pd.Timestamp('2021-07-20')    # NVDA 4-for-1


def load():
    d = pd.read_csv(DATA_PATH)
    d['DateTime'] = pd.to_datetime(d['DateTime'])
    return d.sort_values(['Symbol', 'DateTime']).reset_index(drop=True)


def nvda_split_pair(d):
    """The unified panel holds the back-adjusted NVDA close; invert the split
    factors to recover the raw (pre-adjustment) series for the 'before' panel."""
    nv = d[d['Symbol'] == 'NVDA'][['DateTime', 'Close']].copy()
    raw = nv['Close'].to_numpy(dtype=float).copy()
    raw[nv['DateTime'].values < np.datetime64(SPLIT_10)] *= 10
    raw[nv['DateTime'].values < np.datetime64(SPLIT_4)] *= 4   # cumulative 40x pre-2021

    for tag, series, title in [('Pre_ADJ', raw, 'NVDA close, raw (as recorded)'),
                               ('ADJ', nv['Close'].to_numpy(), 'NVDA close, split-adjusted')]:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(nv['DateTime'], series, lw=0.7, color='#76B900')
        for s in (SPLIT_4, SPLIT_10):
            ax.axvline(s, color='grey', ls='--', lw=0.8)
        ax.set_title(title)
        ax.set_ylabel('USD')
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f'NVDA_{tag}.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)
    print('wrote NVDA_Pre_ADJ.png, NVDA_ADJ.png')


def correlation_eras(d):
    d = d.copy()
    d['r'] = d.groupby('Symbol')['VWAP'].transform(lambda x: np.log(x / x.shift(1)))
    equities = ['NVDA', 'AMD', 'QQQ']
    wide = d.pivot_table(index='DateTime', columns='Symbol', values='r')[equities].dropna()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (label, lo, hi) in zip(axes, [('Crypto era (2018-2021)', '2018', '2021'),
                                          ('AI era (2022-2025)', '2022', '2025')]):
        c = wide.loc[lo:hi].corr()
        im = ax.imshow(c, vmin=0.4, vmax=1.0, cmap='viridis')
        ax.set_xticks(range(len(equities))); ax.set_xticklabels(equities)
        ax.set_yticks(range(len(equities))); ax.set_yticklabels(equities)
        for i in range(len(equities)):
            for j in range(len(equities)):
                ax.text(j, i, f'{c.iloc[i, j]:.2f}', ha='center', va='center',
                        color='white' if c.iloc[i, j] < 0.85 else 'black')
        ax.set_title(label)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'return_correlation_eras.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote return_correlation_eras.png')


def price_events(d):
    colors = {'NVDA': '#76B900', 'AMD': '#ED1C24', 'QQQ': '#0066CC'}
    events = [('2020-03-16', 'COVID crash'), ('2021-11-08', 'Crypto peak'),
              ('2022-03-16', 'Rate-hike cycle'), ('2022-11-30', 'ChatGPT'),
              ('2024-06-10', 'NVDA 10:1 split'), ('2025-01-27', 'DeepSeek')]
    fig, ax = plt.subplots(figsize=(11, 5))
    for sym, col in colors.items():
        s = d[d['Symbol'] == sym]
        ax.plot(s['DateTime'], s['Close'], lw=0.8, color=col, label=sym)
    ax.axvspan(pd.Timestamp('2018-01-01'), ERA_SPLIT, color='grey', alpha=0.06)
    ax.axvspan(ERA_SPLIT, pd.Timestamp('2026-01-01'), color='orange', alpha=0.05)
    ymax = d[d['Symbol'].isin(colors)]['Close'].max()
    for date, name in events:
        t = pd.Timestamp(date)
        ax.axvline(t, color='grey', ls=':', lw=0.8)
        ax.text(t, ymax * 0.98, name, rotation=90, va='top', ha='right', fontsize=8, color='grey')
    ax.set_ylabel('Split-adjusted close (USD)')
    ax.set_title('VWAP price evolution, 2018-2025, with era shading and key events')
    ax.legend(loc='upper left')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'price_timeseries_events.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote price_timeseries_events.png')


def main():
    d = load()
    nvda_split_pair(d)
    correlation_eras(d)
    price_events(d)


if __name__ == '__main__':
    main()
