import sqlite3
import pandas as pd
DB_FILE = 'market_data_v2.db'


def init_db():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS stock_prices (
            Date TEXT,
            Ticker TEXT,
            Interval TEXT,
            Open REAL,
            High REAL,
            Low REAL,
            Close REAL,
            Volume REAL,
            PRIMARY KEY (Date, Ticker, Interval)
        )
    """
        )
    cursor.execute(
        'CREATE INDEX IF NOT EXISTS idx_ticker_interval ON stock_prices (Ticker, Interval)'
        )
    conn.commit()
    conn.close()


def get_latest_date(ticker, interval='1d'):
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute(
        'SELECT MAX(Date) FROM stock_prices WHERE Ticker = ? AND Interval = ?',
        (ticker, interval))
    result = cursor.fetchone()
    conn.close()
    if result and result[0]:
        return result[0]
    return None


def save_to_db(df, ticker, interval='1d'):
    if df.empty:
        return
    conn = sqlite3.connect(DB_FILE)
    df_save = df.reset_index()
    date_col = df_save.columns[0]
    df_save = df_save.rename(columns={date_col: 'Date'})
    if interval == '1d':
        df_save['Date'] = pd.to_datetime(df_save['Date']).dt.strftime(
            '%Y-%m-%d')
    else:
        df_save['Date'] = pd.to_datetime(df_save['Date']).dt.tz_localize(None
            ).dt.strftime('%Y-%m-%d %H:%M:%S')
    df_save['Ticker'] = ticker
    df_save['Interval'] = interval
    cols_to_keep = ['Date', 'Ticker', 'Interval', 'Open', 'High', 'Low',
        'Close', 'Volume']
    df_save = df_save[[c for c in cols_to_keep if c in df_save.columns]]
    df_save = df_save.drop_duplicates(subset=['Date', 'Ticker', 'Interval'])
    cursor = conn.cursor()
    cols = ['Date', 'Ticker', 'Interval', 'Open', 'High', 'Low', 'Close',
        'Volume']
    active_cols = [c for c in cols if c in df_save.columns]
    placeholders = ', '.join(['?'] * len(active_cols))
    col_str = ', '.join(active_cols)
    sql = (
        f'INSERT OR REPLACE INTO stock_prices ({col_str}) VALUES ({placeholders})'
        )
    try:
        data = df_save[active_cols].values.tolist()
        cursor.executemany(sql, data)
        conn.commit()
    except Exception as e:
        print(f'Error saving to DB for {ticker}: {e}')
    conn.close()


def load_from_db(ticker, interval='1d', start_date=None):
    conn = sqlite3.connect(DB_FILE)
    query = (
        'SELECT Date, Close FROM stock_prices WHERE Ticker = ? AND Interval = ?'
        )
    params = [ticker, interval]
    if start_date:
        query += ' AND Date >= ?'
        params.append(start_date)
    query += ' ORDER BY Date ASC'
    try:
        df = pd.read_sql(query, conn, params=params)
        if not df.empty:
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            df.set_index('Date', inplace=True)
            df = df[~df.index.isna()]
    except Exception as e:
        print(f'Error loading from DB for {ticker}: {e}')
        df = pd.DataFrame()
    conn.close()
    return df
