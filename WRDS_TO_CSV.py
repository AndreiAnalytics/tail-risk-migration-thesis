
import pandas as pd
import os
import datetime

# --- CONFIGURATION ---
input_file = r"C:\Users\andre\Downloads\rxj1cs2sr9kjpakq_csv\rxj1cs2sr9kjpakq.csv"  # Replace with your 40GB file name
output_file = '2018_NVDA_AMD_QQQ.csv' # The final clean CSV
target_tickers = ['NVDA', 'AMD', 'QQQ'] 
chunk_size = 3_000_000                  # Process 3 million rows at a time
import pandas as pd
import os
import datetime

# --- CONFIGURATION: SET YOUR FOLDER HERE ---
# 1. Path to your 40GB file
input_file = r"C:\Users\andre\Downloads\rxj1cs2sr9kjpakq_csv\rxj1cs2sr9kjpakq.csv" 

# 2. Path to where you want to save the result (Change this!)
save_directory = r"C:\Users\andre\Documents\Bachelor_Thesis\Data"

# 3. Name of the final file
output_filename = '2018_NVDA_AMD_QQQ.csv'
# -------------------------------------------

# BUILD FULL OUTPUT PATH
output_path = os.path.join(save_directory, output_filename)
temp_file = os.path.join(save_directory, "temp_worker_file.csv")

# Ensure the target folder exists; if not, create it
if not os.path.exists(save_directory):
    os.makedirs(save_directory)
    print(f"Created new folder: {save_directory}")

# --- PROCESSING LOGIC ---
target_tickers = ['NVDA', 'AMD', 'QQQ'] 
chunk_size = 3_000_000 

print(f"Reading from: {input_file}")
print(f"Saving to: {output_path}")

# Delete old files if they exist to prevent appending to old data
if os.path.exists(temp_file): os.remove(temp_file)
if os.path.exists(output_path): os.remove(output_path)

rows_saved = 0
chunks_processed = 0

try:
    # PHASE 1: STREAMING & FILTERING
    for chunk in pd.read_csv(input_file, chunksize=chunk_size, low_memory=False, on_bad_lines='skip'):
        
        # Identify Ticker Column
        ticker_col = 'SYM_ROOT' if 'SYM_ROOT' in chunk.columns else ('SYMBOL' if 'SYMBOL' in chunk.columns else 'TICKER')
        chunk = chunk[chunk[ticker_col].isin(target_tickers)]
        
        if chunk.empty: continue

        # Datetime Reconstruction
        chunk['Datetime'] = pd.to_datetime(chunk['DATE'].astype(str) + ' ' + chunk['TIME_M'].astype(str), errors='coerce')
        chunk = chunk.dropna(subset=['Datetime'])

        # Time Filter: 4 AM to 8 PM (Includes Pre-market)
        mask = (chunk['Datetime'].dt.hour >= 4) & (chunk['Datetime'].dt.hour < 20)
        chunk = chunk[mask]

        if chunk.empty: continue

        # Keep Bare Essentials
        chunk = chunk[['Datetime', ticker_col, 'PRICE']].rename(columns={ticker_col: 'Ticker', 'PRICE': 'Price'})
        
        # Write to Temp File in target directory
        header = True if rows_saved == 0 else False
        chunk.to_csv(temp_file, mode='a', index=False, header=header)
        
        rows_saved += len(chunk)
        chunks_processed += 1
        if chunks_processed % 10 == 0:
            print(f"  > Scanned ~{chunks_processed * chunk_size / 1e6:.1f}M rows...")

    # PHASE 2: RESAMPLING & PIVOTING
    print("\nFinalizing: Resampling to Hourly Close...")
    df = pd.read_csv(temp_file)
    df['Datetime'] = pd.to_datetime(df['Datetime'])
    
    # Last price of every hour per ticker
    hourly = df.groupby(['Ticker', pd.Grouper(key='Datetime', freq='1h')])['Price'].last().unstack(level=0)
    
    # Save Final Clean CSV
    hourly.dropna(how='all').to_csv(output_path)
    
    # Clean up
    os.remove(temp_file)
    print(f"SUCCESS! Check your folder: {save_directory}")

except Exception as e:
    print(f"ERROR: {e}")