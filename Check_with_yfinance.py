import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

# 1. Load your WRDS 2024 Hourly Data
print("Loading WRDS hourly data...")
# Replace with your actual 2024 WRDS filename
wrds_df = pd.read_csv("C:\\Users\\andre\\Documents\\Bachelor_Thesis\\Data\\2024_NVDA_AMD_QQQ.csv") 

# Convert and localize WRDS time to US/Eastern
wrds_df['DateTime'] = pd.to_datetime(wrds_df['DateTime'])
wrds_df['DateTime'] = wrds_df['DateTime'].dt.tz_localize('US/Eastern', ambiguous='NaT', nonexistent='NaT')

# 2. Download Yahoo Finance Hourly Data (2024)
tickers = ['NVDA', 'AMD', 'QQQ']
print("Downloading Yahoo Finance Hourly Data (including Volume)...")
yf_data = yf.download(
    tickers, 
    start="2024-04-01",  # Keeps us safely inside the 730-day limit
    end="2024-12-31", 
    interval="1h", 
    prepost=True,        # Includes pre-market and after-hours
    progress=False
)

if yf_data.empty:
    print("Error: Yahoo Finance returned no data. Check your internet or date range.")
else:
    # 3. Restructure Yahoo Data
    print("Restructuring Yahoo data...")
    yf_subset = yf_data[['Close', 'Volume']].stack(level=1).reset_index()
    
    ticker_col = 'Ticker' if 'Ticker' in yf_subset.columns else 'level_1'
    yf_subset = yf_subset.rename(columns={
        'Datetime': 'DateTime', 
        ticker_col: 'Symbol', 
        'Close': 'YF_Close', 
        'Volume': 'YF_Volume'
    })

    # Timezone alignment & 30-Minute Shift Fix (Rounds 09:30 down to 09:00)
    yf_subset['DateTime'] = pd.to_datetime(yf_subset['DateTime']).dt.tz_convert('US/Eastern')
    yf_subset['DateTime'] = yf_subset['DateTime'].dt.floor('h')

    # 4. Merge Datasets
    print("Merging datasets for comparison...")
    comparison_df = pd.merge(
        wrds_df[['Symbol', 'DateTime', 'Close', 'Volume']], 
        yf_subset[['Symbol', 'DateTime', 'YF_Close', 'YF_Volume']], 
        on=['Symbol', 'DateTime'], 
        how='inner'
    )

    if comparison_df.empty:
        print("\n[!] WARNING: The merge failed. No matching hours were found.")
    else:
        # 5. Calculate Differences (Absolute and Percentage)
        
        # Absolute Differences (Raw values: Dollars and Shares)
        comparison_df['Price_Diff_Abs'] = abs(comparison_df['Close'] - comparison_df['YF_Close'])
        comparison_df['Vol_Diff_Abs'] = abs(comparison_df['Volume'] - comparison_df['YF_Volume'])
        
        # Percentage Differences
        comparison_df['Price_Diff_Pct'] = (comparison_df['Price_Diff_Abs'] / comparison_df['YF_Close']) * 100
        comparison_df['Vol_Diff_Pct'] = (comparison_df['Vol_Diff_Abs'] / (comparison_df['YF_Volume'] + 1)) * 100

        print(f"\n=== Successfully matched {len(comparison_df)} hourly periods ===")
        
        # --- PRICE SUMMARY ---
        print("\n" + "="*30)
        print("💰 PRICE DIFFERENCE SUMMARY")
        print("="*30)
        print("Mean ABSOLUTE Price Difference ($) by Symbol:")
        print(comparison_df.groupby('Symbol')['Price_Diff_Abs'].mean().round(4))
        print("\nMean PERCENTAGE Price Difference (%) by Symbol:")
        print(comparison_df.groupby('Symbol')['Price_Diff_Pct'].mean().round(4))
        
        # --- VOLUME SUMMARY ---
        print("\n" + "="*30)
        print("📊 VOLUME DIFFERENCE SUMMARY")
        print("="*30)
        print("Mean ABSOLUTE Volume Difference (Shares) by Symbol:")
        print(comparison_df.groupby('Symbol')['Vol_Diff_Abs'].mean().round(2))
        print("\nMean PERCENTAGE Volume Difference (%) by Symbol:")
        print(comparison_df.groupby('Symbol')['Vol_Diff_Pct'].mean().round(4))

        # 6. Plotting
        for ticker in tickers:
            ticker_data = comparison_df[comparison_df['Symbol'] == ticker].sort_values('DateTime')
            
            if ticker_data.empty:
                continue

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
            fig.suptitle(f'Validation: WRDS vs Yahoo Finance ({ticker} - 2024)', fontsize=16, fontweight='bold')

            # Price Plot
            ax1.plot(ticker_data['DateTime'], ticker_data['Close'], label='WRDS Close', color='blue', alpha=0.7, linewidth=2)
            ax1.plot(ticker_data['DateTime'], ticker_data['YF_Close'], label='Yahoo Finance Close', color='red', alpha=0.7, linestyle='--')
            ax1.set_title(f'{ticker} Hourly Close Price (Mean Diff: ${ticker_data["Price_Diff_Abs"].mean():.3f})', fontsize=12)
            ax1.set_ylabel('Price ($)')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            # Volume Plot
            ax2.plot(ticker_data['DateTime'], ticker_data['Volume'], label='WRDS Volume', color='green', alpha=0.6, linewidth=1.5)
            ax2.plot(ticker_data['DateTime'], ticker_data['YF_Volume'], label='Yahoo Finance Volume', color='orange', alpha=0.6, linestyle='--')
            ax2.set_title(f'{ticker} Hourly Volume (Mean Diff: {ticker_data["Vol_Diff_Abs"].mean():,.0f} shares)', fontsize=12)
            ax2.set_ylabel('Volume (Shares)')
            ax2.set_xlabel('Date')
            ax2.legend()
            ax2.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.show()

        # Display Top 5 biggest Absolute Volume discrepancies
        print("\n=== Top 5 Biggest ABSOLUTE VOLUME Discrepancies ===")
        biggest_vol_abs = comparison_df.sort_values(by='Vol_Diff_Abs', ascending=False).head(5)
        print(biggest_vol_abs[['Symbol', 'DateTime', 'Volume', 'YF_Volume', 'Vol_Diff_Abs', 'Vol_Diff_Pct']])