import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import streamlit as st


@st.cache_data(ttl=60)
def get_live_ticker_stats(tickers):
    if not tickers:
        return pd.DataFrame()
    try:
        data = yf.download(tickers, period='1d', interval='1m', group_by=
            'ticker', auto_adjust=True, progress=False)
        if data.empty:
            data = yf.download(tickers, period='5d', group_by='ticker',
                auto_adjust=True, progress=False)
        results = []
        for t in tickers:
            try:
                if isinstance(data.columns, pd.MultiIndex):
                    if t not in data.columns.levels[0]:
                        continue
                    hist = data[t]
                else:
                    hist = data
                hist = hist.dropna(subset=['Close'])
                if hist.empty:
                    continue
                last_row = hist.iloc[-1]
                price = last_row['Close']
                volume = last_row['Volume']
                trade_date = last_row.name
                if len(hist) > 1:
                    prev_close = hist.iloc[-2]['Close']
                    if prev_close != 0:
                        change = price - prev_close
                        pct_change = change / prev_close * 100
                    else:
                        change = price
                        pct_change = 0.0
                else:
                    change = price
                    pct_change = 0.0
                results.append({'Ticker': t, 'Price': price, 'Change':
                    change, 'Change %': pct_change, 'Volume': volume,
                    'Last Updated': datetime.now().strftime('%H:%M:%S'),
                    'Trade Date': trade_date})
            except Exception as inner_e:
                print(f'Error parsing live data for {t}: {inner_e}')
        df = pd.DataFrame(results)
        if not df.empty:
            df = df.sort_values(by='Change %', ascending=False)
        return df
    except Exception as e:
        print(f'Batch live fetch failed: {e}')
        return pd.DataFrame()


@st.cache_data(ttl=60)
def get_intraday_data(ticker, interval='5m', period='1d'):
    try:
        df = yf.download(ticker, interval=interval, period=period, progress
            =False, auto_adjust=True)
        if df.empty and period == '1d':
            df = yf.download(ticker, interval=interval, period='5d',
                progress=False, auto_adjust=True)
        if df.empty:
            return pd.DataFrame()
        if df.index.tz is None:
            try:
                df.index = df.index.tz_localize('UTC').tz_convert(
                    'Asia/Kolkata')
            except Exception:
                pass
        else:
            df.index = df.index.tz_convert('Asia/Kolkata')
        live_stats = get_live_ticker_stats([ticker])
        if not live_stats.empty:
            price = live_stats.iloc[0]['Price']
            trade_date = pd.to_datetime(live_stats.iloc[0]['Trade Date'])
            if trade_date.tzinfo is None:
                trade_date = trade_date.tz_localize('UTC').tz_convert(
                    'Asia/Kolkata')
            else:
                trade_date = trade_date.tz_convert('Asia/Kolkata')
            last_idx = df.index[-1]
            if last_idx < trade_date:
                new_row = pd.DataFrame(index=[trade_date], columns=df.columns)
                new_row.iloc[0] = df.iloc[-1].values
                for col in ['Close', 'Price']:
                    if col in df.columns:
                        new_row.at[trade_date, col] = price
                df = pd.concat([df, new_row])
        return df
    except Exception as e:
        print(f'Error fetching intraday for {ticker}: {e}')
        return pd.DataFrame()


def get_market_status():
    from datetime import timezone
    now_utc = datetime.now(timezone.utc)
    ist_now = now_utc + timedelta(hours=5, minutes=30)
    if ist_now.weekday() >= 5:
        return 'Closed (Weekend)'
    curr_time = ist_now.time()
    market_open = datetime.strptime('09:15', '%H:%M').time()
    market_close = datetime.strptime('15:30', '%H:%M').time()
    if market_open <= curr_time <= market_close:
        return 'Open'
    return 'Closed'
