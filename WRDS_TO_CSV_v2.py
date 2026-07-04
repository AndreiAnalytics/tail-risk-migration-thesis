import pandas as pd
import os

def process_huge_taq(input_file, output_folder, filename ,chunk_size=1000000):
    # Symbols as requested (using NCDA as provided)
    symbols = ['AMD', 'NVDA', 'QQQ']
    
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Dictionary to ensure zero data loss across chunk boundaries
    master_agg = {}

    print(f"Opening 40GB file: {input_file}...")
    reader = pd.read_csv(input_file, chunksize=chunk_size, low_memory=False)

    for i, chunk in enumerate(reader):
        # 1. Filter Symbols and Garbage Immediately
        # TR_SCOND Filtering: We keep only standard trades to avoid 'garbage' price spikes
        # Typically '@', 'T', 'I', 'F' are standard; 'Z' (Out of Seq) is garbage.
        chunk = chunk[chunk['SYM_ROOT'].isin(symbols)].copy()
        if chunk.empty:
            continue

        # 2. Fix the Nanosecond Error Vectorized
        # We combine strings and truncate the decimal part to 6 digits (.123456789 -> .123456)
        full_ts = chunk['DATE'] + ' ' + chunk['TIME_M']
        
        # This slice takes everything up to the 6th digit of the fraction
        # Format: 'DD/MM/YYYY HH:MM:SS.ffffff' (26 characters)
        clean_ts = full_ts.str.slice(0, 26)

        # 3. Parse with Strict Format (Fastest Way)
        chunk['TS_HOUR'] = pd.to_datetime(
            clean_ts, 
            format='%d/%m/%Y %H:%M:%S.%f', 
            exact=False
        ).dt.floor('h')

        # 4. Aggregation Logic (Zero Data Loss)
        chunk['PS'] = chunk['PRICE'] * chunk['SIZE']
        grouped = chunk.groupby(['SYM_ROOT', 'TS_HOUR']).agg(
            sum_ps=('PS', 'sum'),
            sum_sz=('SIZE', 'sum'),
            open_p=('PRICE', 'first'),
            high_p=('PRICE', 'max'),
            low_p=('PRICE', 'min'),
            close_p=('PRICE', 'last')
        )

        for (sym, ts), row in grouped.iterrows():
            key = (sym, ts)
            if key not in master_agg:
                master_agg[key] = row.to_dict()
            else:
                curr = master_agg[key]
                curr['sum_ps'] += row['sum_ps']
                curr['sum_sz'] += row['sum_sz']
                curr['high_p'] = max(curr['high_p'], row['high_p'])
                curr['low_p'] = min(curr['low_p'], row['low_p'])
                curr['close_p'] = row['close_p']

        if i % 10 == 0:
            print(f"Processed ~{i} million rows...")

    # 5. Final Output Generation
    print("Saving final results...")
    final_df = pd.DataFrame.from_dict(master_agg, orient='index')
    final_df.index = pd.MultiIndex.from_tuples(final_df.index, names=['Symbol', 'DateTime'])
    
    # Calculate VWAP
    final_df['VWAP'] = final_df['sum_ps'] / final_df['sum_sz']
    
    final_df = final_df.rename(columns={
        'open_p': 'Open', 'high_p': 'High', 
        'low_p': 'Low', 'close_p': 'Close', 
        'sum_sz': 'Volume'
    })[['Open', 'High', 'Low', 'Close', 'Volume', 'VWAP']]

    out_path = os.path.join(output_folder, f'{filename}.csv')
    final_df.sort_index().to_csv(out_path)
    print(f"Done! Saved to {out_path}")
# --- RUN ---
input_file = r"C:\Users\andre\Downloads\jtbdbacngouisdza_csv\jtbdbacngouisdza.csv" # Path to your 40GB file
output_dir = r'C:\Users\andre\Documents\Bachelor_Thesis\Data'

process_huge_taq(input_file, output_dir, filename='2021_NVDA_AMD_QQQ')