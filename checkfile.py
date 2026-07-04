import wrds
import wrds
import pandas as pd
import os

def process_taq_year_wrds_daily(db, output_folder, year):
    # Tuple format required for SQL IN clause
    symbols = ('NVDA', 'AMD', 'QQQ')

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    print(f"\n{'='*50}")
    print(f"Processing year: {year} (Day-by-Day Architecture)")
    print(f"{'='*50}")

    # Create a list of business days for the year to skip weekends
    days = pd.date_range(start=f'{year}-01-01', end=f'{year}-12-31', freq='B')
    
    daily_aggs = []
    total_rows = 0

    for current_date in days:
        date_str = current_date.strftime('%Y-%m-%d')
        
        # Using %% to safely escape the wildcard for SQLAlchemy/psycopg2
        # ORDER BY time_m guarantees our Open and Close prices are deterministic
        query = f"""
            SELECT 
                sym_root, sym_suffix, date, time_m,
                price, size, tr_scond, tr_corr
            FROM taqmsec.ctm_{year}
            WHERE sym_root IN {symbols}
              AND date = '{date_str}'
              AND tr_corr = '00'
              AND tr_scond NOT SIMILAR TO '%%[ZLWCNRUPV]%%'
            ORDER BY time_m
        """

        chunk = db.raw_sql(query, date_cols=['date'])

        # Skip holidays or days where these tickers didn't trade
        if chunk.empty:
            continue

        rows_in_day = len(chunk)
        total_rows += rows_in_day

        # --- TIMESTAMP PARSING ---
        chunk['TS_HOUR'] = pd.to_datetime(
            chunk['date'].astype(str) + ' ' + chunk['time_m'].astype(str),
            format='mixed'
        ).dt.floor('h')

        # --- VWAP NUMERATOR ---
        chunk['PS'] = chunk['price'] * chunk['size']

        # --- AGGREGATE DAY ---
        # With the data chronologically sorted, 'first' and 'last' are mathematically perfect
        grouped = chunk.groupby(['sym_root', 'TS_HOUR']).agg(
            sum_ps  = ('PS',    'sum'),
            sum_sz  = ('size',  'sum'),
            open_p  = ('price', 'first'),
            high_p  = ('price', 'max'),
            low_p   = ('price', 'min'),
            close_p = ('price', 'last')
        ).reset_index()

        daily_aggs.append(grouped)
        
        print(f"  Processed {date_str} | Rows: {rows_in_day:>9,} | Total so far: {total_rows:>12,}")

    # --- FINAL OUTPUT ---
    print(f"\nAssembling final DataFrame for {year}...")
    
    if not daily_aggs:
        print("No data found for this year.")
        return None

    # Concatenate all daily aggregations efficiently
    final_df = pd.concat(daily_aggs, ignore_index=True)
    
    final_df = final_df.set_index(['sym_root', 'TS_HOUR'])
    final_df.index.names = ['Symbol', 'DateTime']
    
    final_df['VWAP'] = final_df['sum_ps'] / final_df['sum_sz']
    final_df = final_df.rename(columns={
        'open_p' : 'Open',
        'high_p' : 'High',
        'low_p'  : 'Low',
        'close_p': 'Close',
        'sum_sz' : 'Volume'
    })[['Open', 'High', 'Low', 'Close', 'Volume', 'VWAP']]

    final_df = final_df.sort_index()

    # Saving with a different name so it doesn't overwrite your original data
    out_path = os.path.join(output_folder, f'{year}_NVDA_AMD_QQQ_daily_v2.csv')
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

process_taq_year_wrds_daily(db, output_dir, year=2018)

db.close()
"""
query = 
"""
"""
    SELECT COUNT(*) as total,
           SUM(CASE WHEN tr_scond SIMILAR TO '%%[ZLWCNRUPV]%%' THEN 1 ELSE 0 END) as flagged,
           SUM(CASE WHEN tr_corr != '00' THEN 1 ELSE 0 END) as bad_corr
    FROM taqmsec.ctm_2018
    WHERE sym_root IN ('NVDA', 'AMD', 'QQQ')
"""
"""
db = wrds.Connection(wrds_username='amija', wrds_password='93pfw7U4uEWXV?z')
df = db.raw_sql(query)
print(df)

"""