import wrds
import pandas as pd
import os

from datetime import datetime
import calendar

def process_taq_year_wrds(db, output_folder, year, chunk_size=5_000_000):

    symbols = ('NVDA', 'AMD', 'QQQ')

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    master_agg = {}
    total_rows = 0

    print(f"\n{'='*50}")
    print(f"Processing year: {year}")
    print(f"{'='*50}")

    # --- PAGINATE BY MONTH ---
    for month in range(1, 13):
        # Get first and last day of month
        first_day = f"{year}-{month:02d}-01"
        last_day  = f"{year}-{month:02d}-{calendar.monthrange(year, month)[1]:02d}"

        print(f"\n  Fetching {year}-{month:02d} "
              f"({first_day} → {last_day})...")

        offset    = 0
        chunk_num = 0

        while True:
            query = f"""
                SELECT 
                    sym_root, sym_suffix, date, time_m,
                    price, size, tr_scond, tr_corr
                FROM taqmsec.ctm_{year}
                WHERE sym_root IN {symbols}
                  AND date BETWEEN '{first_day}' AND '{last_day}'
                  AND tr_corr = '00'
                  AND tr_scond NOT SIMILAR TO '%%[ZLWCNRUPV]%%'
                LIMIT {chunk_size} OFFSET {offset}
            """

            chunk = db.raw_sql(query, date_cols=['date'])

            if chunk.empty:
                print(f"    Month {month:02d} done | "
                      f"Total rows so far: {total_rows:,}")
                break

            total_rows += len(chunk)

            # --- TIMESTAMP PARSING ---
            chunk['TS_HOUR'] = pd.to_datetime(
                chunk['date'].astype(str) + ' ' + chunk['time_m'].astype(str),
                format='mixed'
            ).dt.floor('h')

            # --- VWAP NUMERATOR ---
            chunk['PS'] = chunk['price'] * chunk['size']

            # --- AGGREGATE CHUNK ---
            grouped = chunk.groupby(['sym_root', 'TS_HOUR']).agg(
                sum_ps  = ('PS',    'sum'),
                sum_sz  = ('size',  'sum'),
                open_p  = ('price', 'first'),
                high_p  = ('price', 'max'),
                low_p   = ('price', 'min'),
                close_p = ('price', 'last')
            ).reset_index()

            # --- BOUNDARY-SAFE MERGE ---
            for _, row in grouped.iterrows():
                key = (row['sym_root'], row['TS_HOUR'])
                if key not in master_agg:
                    master_agg[key] = {
                        'sum_ps' : row['sum_ps'],
                        'sum_sz' : row['sum_sz'],
                        'open_p' : row['open_p'],
                        'high_p' : row['high_p'],
                        'low_p'  : row['low_p'],
                        'close_p': row['close_p']
                    }
                else:
                    curr = master_agg[key]
                    curr['sum_ps']  += row['sum_ps']
                    curr['sum_sz']  += row['sum_sz']
                    curr['high_p']   = max(curr['high_p'], row['high_p'])
                    curr['low_p']    = min(curr['low_p'],  row['low_p'])
                    curr['close_p']  = row['close_p']

            print(f"    Chunk {chunk_num} | "
                  f"Rows: {len(chunk):>9,} | "
                  f"Total: {total_rows:>12,}")

            offset    += chunk_size
            chunk_num += 1

    # --- FINAL OUTPUT ---
    print(f"\nAssembling final DataFrame for {year}...")
    final_df = pd.DataFrame.from_dict(master_agg, orient='index')
    final_df.index = pd.MultiIndex.from_tuples(
        final_df.index, names=['Symbol', 'DateTime']
    )
    final_df['VWAP'] = final_df['sum_ps'] / final_df['sum_sz']
    final_df = final_df.rename(columns={
        'open_p' : 'Open',
        'high_p' : 'High',
        'low_p'  : 'Low',
        'close_p': 'Close',
        'sum_sz' : 'Volume'
    })[['Open', 'High', 'Low', 'Close', 'Volume', 'VWAP']]

    final_df = final_df.sort_index()

    out_path = os.path.join(output_folder, f'{year}_NVDA_AMD_QQQ.csv')
    final_df.to_csv(out_path)

    print(f"\nSaved  → {out_path}")
    print(f"Total clean rows  : {total_rows:,}")
    print(f"Total hourly bars : {len(final_df):,}")
    print(f"Symbols found     : {final_df.index.get_level_values('Symbol').unique().tolist()}")
    print(f"Date range        : {final_df.index.get_level_values('DateTime').min()} "
          f"→ {final_df.index.get_level_values('DateTime').max()}")

    return final_df



output_dir = r'C:\Users\andre\Documents\Bachelor_Thesis\Data'

db = wrds.Connection(wrds_username='amija', wrds_password='93pfw7U4uEWXV?z')

YEAR = [2024,2025]
for Y in YEAR:
    process_taq_year_wrds(db, output_dir, year=Y)

db.close()