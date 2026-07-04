import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np

# =============================================================
# 1. Load WRDS 2024 Hourly Data
# =============================================================
print("Loading WRDS hourly data...")
wrds_df = pd.read_csv(
    r"C:\Users\andre\Documents\Bachelor_Thesis\Data\2024_NVDA_AMD_QQQ.csv"
)

wrds_df['DateTime'] = pd.to_datetime(wrds_df['DateTime'])
wrds_df['DateTime'] = wrds_df['DateTime'].dt.tz_localize(
    'US/Eastern', ambiguous='NaT', nonexistent='NaT'
)

# =============================================================
# 2. Download Yahoo Finance Hourly Data
# =============================================================
tickers = ['NVDA', 'AMD', 'QQQ']
print("Downloading Yahoo Finance hourly data...")
yf_data = yf.download(
    tickers,
    start="2024-04-01",
    end="2024-12-31",
    interval="1h",
    prepost=True,
    progress=False
)

if yf_data.empty:
    print("Error: Yahoo Finance returned no data.")
else:

    # =============================================================
    # 3. Restructure Yahoo Data + Compute HLC/3 VWAP Approximation
    # Yahoo does not provide VWAP directly at hourly level.
    # Standard approximation: VWAP ≈ (High + Low + Close) / 3
    # =============================================================
    print("Restructuring Yahoo data and computing HLC/3 VWAP...")

    yf_subset = yf_data[['High', 'Low', 'Close', 'Volume']].stack(level=1).reset_index()
    ticker_col = 'Ticker' if 'Ticker' in yf_subset.columns else 'level_1'
    yf_subset = yf_subset.rename(columns={
        'Datetime'  : 'DateTime',
        ticker_col  : 'Symbol',
        'Close'     : 'YF_Close',
        'Volume'    : 'YF_Volume',
        'High'      : 'YF_High',
        'Low'       : 'YF_Low',
    })

    yf_subset['YF_VWAP'] = (
        yf_subset['YF_High'] + yf_subset['YF_Low'] + yf_subset['YF_Close']
    ) / 3

    yf_subset['DateTime'] = pd.to_datetime(
        yf_subset['DateTime']
    ).dt.tz_convert('US/Eastern')
    yf_subset['DateTime'] = yf_subset['DateTime'].dt.floor('h')

    # =============================================================
    # 4. Merge Datasets
    # =============================================================
    print("Merging WRDS and Yahoo data...")
    comparison_df = pd.merge(
        wrds_df[['Symbol', 'DateTime', 'Close', 'VWAP', 'Volume']],
        yf_subset[['Symbol', 'DateTime', 'YF_Close', 'YF_VWAP', 'YF_Volume']],
        on=['Symbol', 'DateTime'],
        how='inner'
    )

    if comparison_df.empty:
        print("\n[!] WARNING: Merge failed — no matching hours found.")
    else:
        print(f"\nSuccessfully matched {len(comparison_df):,} hourly periods.")

        # =============================================================
        # 5. Compute Differences
        # =============================================================

        # VWAP
        comparison_df['VWAP_Diff_Abs'] = abs(
            comparison_df['VWAP'] - comparison_df['YF_VWAP']
        )
        comparison_df['VWAP_Diff_Pct'] = (
            comparison_df['VWAP_Diff_Abs'] / comparison_df['YF_VWAP']
        ) * 100

        # Close price
        comparison_df['Price_Diff_Abs'] = abs(
            comparison_df['Close'] - comparison_df['YF_Close']
        )
        comparison_df['Price_Diff_Pct'] = (
            comparison_df['Price_Diff_Abs'] / comparison_df['YF_Close']
        ) * 100

        # Volume
        comparison_df['Vol_Diff_Abs'] = abs(
            comparison_df['Volume'] - comparison_df['YF_Volume']
        )
        comparison_df['Vol_Diff_Pct'] = (
            comparison_df['Vol_Diff_Abs'] / (comparison_df['YF_Volume'] + 1)
        ) * 100

        # =============================================================
        # 6. Summary Statistics
        # =============================================================
        print("\n" + "="*50)
        print("VWAP DIFFERENCE SUMMARY")
        print("(Yahoo VWAP approximated as HLC/3)")
        print("="*50)
        print("\nMean ABSOLUTE VWAP Difference ($):")
        print(comparison_df.groupby('Symbol')['VWAP_Diff_Abs'].mean().round(4))
        print("\nMean PERCENTAGE VWAP Difference (%):")
        print(comparison_df.groupby('Symbol')['VWAP_Diff_Pct'].mean().round(4))

        print("\n" + "="*50)
        print("CLOSE PRICE DIFFERENCE SUMMARY")
        print("="*50)
        print("\nMean ABSOLUTE Close Difference ($):")
        print(comparison_df.groupby('Symbol')['Price_Diff_Abs'].mean().round(4))
        print("\nMean PERCENTAGE Close Difference (%):")
        print(comparison_df.groupby('Symbol')['Price_Diff_Pct'].mean().round(4))

        print("\n" + "="*50)
        print("VOLUME DIFFERENCE SUMMARY")
        print("="*50)
        print("\nMean ABSOLUTE Volume Difference (shares):")
        print(comparison_df.groupby('Symbol')['Vol_Diff_Abs'].mean().round(0))
        print("\nMean PERCENTAGE Volume Difference (%):")
        print(comparison_df.groupby('Symbol')['Vol_Diff_Pct'].mean().round(4))

        print("\n=== Top 5 Biggest VWAP Discrepancies ===")
        print(comparison_df.sort_values('VWAP_Diff_Abs', ascending=False).head(5)[
            ['Symbol', 'DateTime', 'VWAP', 'YF_VWAP', 'VWAP_Diff_Abs', 'VWAP_Diff_Pct']
        ])

        # =============================================================
        # 7. Plots — one figure per symbol, 3 panels each
        # =============================================================
        print("\nGenerating plots...")

        colors = {
            'WRDS'  : {'price': '#1f77b4', 'vwap': '#2ca02c', 'vol': '#2ca02c'},
            'Yahoo' : {'price': '#d62728', 'vwap': '#ff7f0e', 'vol': '#ff7f0e'},
        }

        for ticker in tickers:
            df_t = comparison_df[
                comparison_df['Symbol'] == ticker
            ].sort_values('DateTime').copy()

            if df_t.empty:
                print(f"  No data for {ticker}, skipping.")
                continue

            fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)
            fig.suptitle(
                f'WRDS vs Yahoo Finance Validation — {ticker} (2024)',
                fontsize=15, fontweight='bold', y=0.98
            )

            # --- Panel 1: Close Price ---
            ax1 = axes[0]
            ax1.plot(
                df_t['DateTime'], df_t['Close'],
                label='WRDS Close', color=colors['WRDS']['price'],
                linewidth=1.2, alpha=0.85
            )
            ax1.plot(
                df_t['DateTime'], df_t['YF_Close'],
                label='Yahoo Close', color=colors['Yahoo']['price'],
                linewidth=1.2, linestyle='--', alpha=0.85
            )
            mean_diff = df_t['Price_Diff_Pct'].mean()
            ax1.set_title(
                f'Close Price  |  Mean abs diff: ${df_t["Price_Diff_Abs"].mean():.3f}'
                f'  ({mean_diff:.3f}%)',
                fontsize=10
            )
            ax1.set_ylabel('Price ($)')
            ax1.legend(fontsize=9)
            ax1.grid(True, alpha=0.25)

            # --- Panel 2: VWAP ---
            ax2 = axes[1]
            ax2.plot(
                df_t['DateTime'], df_t['VWAP'],
                label='WRDS VWAP', color=colors['WRDS']['vwap'],
                linewidth=1.2, alpha=0.85
            )
            ax2.plot(
                df_t['DateTime'], df_t['YF_VWAP'],
                label='Yahoo HLC/3', color=colors['Yahoo']['vwap'],
                linewidth=1.2, linestyle='--', alpha=0.85
            )
            vwap_mean = df_t['VWAP_Diff_Pct'].mean()
            ax2.set_title(
                f'VWAP vs HLC/3  |  Mean abs diff: ${df_t["VWAP_Diff_Abs"].mean():.3f}'
                f'  ({vwap_mean:.3f}%)',
                fontsize=10
            )
            ax2.set_ylabel('Price ($)')
            ax2.legend(fontsize=9)
            ax2.grid(True, alpha=0.25)

            # --- Panel 3: Volume ---
            ax3 = axes[2]
            ax3.plot(
                df_t['DateTime'], df_t['Volume'],
                label='WRDS Volume', color=colors['WRDS']['vol'],
                linewidth=1.0, alpha=0.75
            )
            ax3.plot(
                df_t['DateTime'], df_t['YF_Volume'],
                label='Yahoo Volume', color=colors['Yahoo']['vol'],
                linewidth=1.0, linestyle='--', alpha=0.75
            )
            ax3.set_title(
                f'Volume  |  Mean abs diff: {df_t["Vol_Diff_Abs"].mean():,.0f} shares'
                f'  ({df_t["Vol_Diff_Pct"].mean():.2f}%)',
                fontsize=10
            )
            ax3.set_ylabel('Shares')
            ax3.set_xlabel('Date')
            ax3.yaxis.set_major_formatter(
                plt.FuncFormatter(lambda x, _: f'{x/1e6:.1f}M')
            )
            ax3.legend(fontsize=9)
            ax3.grid(True, alpha=0.25)

            # X-axis formatting
            ax3.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
            ax3.xaxis.set_major_locator(mdates.MonthLocator())
            plt.setp(ax3.xaxis.get_majorticklabels(), rotation=30, ha='right')

            plt.tight_layout()
            save_path = (
                rf"C:\Users\andre\Documents\Bachelor_Thesis\Data"
                rf"\validation_{ticker}_2024.png"
            )
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"  Saved: {save_path}")
            plt.show()

        print("\nDone.")