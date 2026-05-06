import yfinance as yf
import pandas as pd
import streamlit as st
from src.database import init_db, save_to_db, load_from_db, get_latest_date
from src.live_data import get_live_ticker_stats
init_db()


def get_sector_map():
    return {'Indices': ['^NSEI', '^BSESN', '^CNXIT', '^CNXAUTO',
        '^CNXPHARMA', '^CNXMETAL', '^CNXREALTY', '^CNXFMCG', '^CNXENERGY',
        '^CNXINFRA', '^NSEBANK', '^CNXPSUBANK', '^CNXSERVICE', '^CNXCONSUM'
        ], 'Banking & Finance': ['HDFCBANK.NS', 'ICICIBANK.NS', 'SBIN.NS',
        'KOTAKBANK.NS', 'AXISBANK.NS', 'INDUSINDBK.NS', 'BAJFINANCE.NS',
        'BAJAJFINSV.NS', 'BANKBARODA.NS', 'PNB.NS', 'CHOLAFIN.NS',
        'SBILIFE.NS', 'HDFCLIFE.NS', 'SHRIRAMFIN.NS', 'PFC.NS', 'RECLTD.NS',
        'IRFC.NS', 'ICICIGI.NS', 'MUTHOOTFIN.NS'], 'Technology (IT)': [
        'TCS.NS', 'INFY.NS', 'HCLTECH.NS', 'WIPRO.NS', 'TECHM.NS',
        'LTIM.NS', 'PERSISTENT.NS', 'COFORGE.NS', 'MPHASIS.NS', 'LTTS.NS',
        'OFSS.NS', 'KPITTECH.NS'], 'Energy, Oil & Gas': ['RELIANCE.NS',
        'ONGC.NS', 'NTPC.NS', 'POWERGRID.NS', 'BPCL.NS', 'IOC.NS',
        'GAIL.NS', 'TATAPOWER.NS', 'ADANIENSOL.NS', 'COALINDIA.NS',
        'ADANIGREEN.NS', 'ADANIPOWER.NS', 'NHPC.NS', 'OIL.NS'],
        'Automobile': ['MARUTI.NS', 'M&M.NS', 'TATAMOTORS.NS',
        'BAJAJ-AUTO.NS', 'EICHERMOT.NS', 'HEROMOTOCO.NS', 'TVSMOTOR.NS',
        'ASHOKLEY.NS', 'BHARATFORG.NS', 'MRF.NS', 'BALKRISIND.NS',
        'MOTHERSON.NS', 'TIINDIA.NS'], 'FMCG': ['ITC.NS', 'HINDUNILVR.NS',
        'NESTLEIND.NS', 'BRITANNIA.NS', 'TATACONSUM.NS', 'GODREJCP.NS',
        'DABUR.NS', 'MARICO.NS', 'VBL.NS', 'COLPAL.NS', 'UNITDSPR.NS',
        'PGHH.NS', 'BERGEPAINT.NS'], 'Pharma & Healthcare': ['SUNPHARMA.NS',
        'DRREDDY.NS', 'CIPLA.NS', 'DIVISLAB.NS', 'APOLLOHOSP.NS',
        'LUPIN.NS', 'AUROPHARMA.NS', 'ALKEM.NS', 'TORNTPHARM.NS',
        'MAXHEALTH.NS', 'MANKIND.NS', 'SYNGENE.NS', 'BIOCON.NS',
        'ZYDUSLIFE.NS'], 'Metals & Mining': ['TATASTEEL.NS', 'HINDALCO.NS',
        'JSWSTEEL.NS', 'VEDL.NS', 'JINDALSTEL.NS', 'NMDC.NS', 'SAIL.NS',
        'HINDZINC.NS', 'APLAPOLLO.NS'], 'Cement & Construction': [
        'ULTRACEMCO.NS', 'GRASIM.NS', 'AMBUJACEM.NS', 'ACC.NS',
        'SHREECEM.NS', 'LT.NS', 'DLF.NS', 'GODREJPROP.NS', 'LODHA.NS',
        'OBEROIRLTY.NS'], 'Capital Goods, Defense & Infra': ['BEL.NS',
        'HAL.NS', 'SIEMENS.NS', 'ABB.NS', 'ADANIPORTS.NS', 'CUMMINSIND.NS',
        'POLYCAB.NS', 'ASTRAL.NS'], 'Chemicals & Fertilizers': ['SRF.NS',
        'PIIND.NS', 'UPL.NS', 'FLUOROCHEM.NS', 'LICI.NS', 'SOLARINDS.NS',
        'COROMANDEL.NS'], 'Telecommunication': ['BHARTIARTL.NS', 'IDEA.NS',
        'INDUSTOWER.NS', 'TATACOMM.NS'], 'Consumer Discretionary': [
        'TITAN.NS', 'ASIANPAINT.NS', 'HAVELLS.NS', 'PIDILITIND.NS',
        'TRENT.NS', 'NAUKRI.NS', 'INDIGO.NS', 'DIXON.NS', 'VOLTAS.NS',
        'PAGEIND.NS', 'EASEMYTRIP.NS', 'NYKAA.NS'], 'Global Markets': [
        '^GSPC', '^IXIC', '^DJI', '^FTSE', '^N225', '^HSI', 'GC=F', 'CL=F',
        'BTC-USD'], 'BSE Select': ['^BSESN', '^BSE100', 'RELIANCE.BO',
        'TCS.BO', 'INFY.BO', 'HDFCBANK.BO']}


@st.cache_data(ttl=3600)
def fetch_data(tickers, period='max', interval='1d'):
    if not tickers:
        return pd.DataFrame()
    if interval != '1d':
        try:
            data = yf.download(tickers, period=period, interval=interval,
                group_by='ticker', auto_adjust=True, threads=True, progress
                =False)
            if data.empty and period == '1d':
                data = yf.download(tickers, period='5d', interval=interval,
                    group_by='ticker', auto_adjust=True, threads=True,
                    progress=False)
            if data.empty:
                return pd.DataFrame()
            if isinstance(data.columns, pd.MultiIndex):
                df_combined = pd.DataFrame()
                for t in tickers:
                    if t in data.columns.levels[0]:
                        try:
                            df_combined[t] = data[t]['Close']
                        except KeyError:
                            pass
                return df_combined
            elif 'Close' in data.columns:
                return data['Close'].to_frame(name=tickers[0])
            else:
                return data.iloc[:, [0]].rename(columns={data.columns[0]:
                    tickers[0]})
        except Exception as e:
            print(f'Intraday fetch failed: {e}')
            return pd.DataFrame()
    df_combined = pd.DataFrame()
    earliest_start = None
    ticker_start_dates = {}
    for ticker in tickers:
        last_date_str = get_latest_date(ticker, interval)
        if last_date_str:
            last_dt = pd.to_datetime(last_date_str)
            ticker_start_dates[ticker] = last_dt
            if earliest_start is None or last_dt < earliest_start:
                earliest_start = last_dt
        else:
            ticker_start_dates[ticker] = None
            earliest_start = None
            break
    all_new_data = pd.DataFrame()
    try:
        if earliest_start:
            start_arg = earliest_start.strftime('%Y-%m-%d')
            all_new_data = yf.download(tickers, start=start_arg, interval=
                interval, group_by='ticker', auto_adjust=True, threads=True,
                progress=False)
        else:
            all_new_data = yf.download(tickers, period=period, interval=
                interval, group_by='ticker', auto_adjust=True, threads=True,
                progress=False)
    except Exception as e:
        print(f'Batch daily fetch failed: {e}')
    for ticker in tickers:
        try:
            if not all_new_data.empty:
                if isinstance(all_new_data.columns, pd.MultiIndex):
                    if ticker in all_new_data.columns.levels[0]:
                        df_to_save = all_new_data[ticker].dropna(subset=[
                            'Close'])
                        if not df_to_save.empty:
                            save_to_db(df_to_save, ticker, interval)
                elif 'Close' in all_new_data.columns:
                    df_to_save = all_new_data.dropna(subset=['Close'])
                    if not df_to_save.empty:
                        save_to_db(df_to_save, ticker, interval)
            df_ticker = load_from_db(ticker, interval=interval)
            if not df_ticker.empty and 'Close' in df_ticker.columns:
                df_combined[ticker] = df_ticker['Close']
        except Exception as e:
            print(f'Error post-processing {ticker}: {e}')
    return df_combined


@st.cache_data(ttl=60)
def load_and_sync_data(tickers, period='1y', interval='1d'):
    df_prices = fetch_data(tickers, period=period, interval=interval)
    if df_prices.empty:
        return df_prices
    live_stats = get_live_ticker_stats(tickers)
    if not live_stats.empty:
        for _, row in live_stats.iterrows():
            t = row['Ticker']
            price = row['Price']
            try:
                trade_date = pd.to_datetime(row['Trade Date'])
                if trade_date.tzinfo is None:
                    trade_date = trade_date.tz_localize('UTC').tz_convert(
                        'Asia/Kolkata')
                else:
                    trade_date = trade_date.tz_convert('Asia/Kolkata')
            except Exception:
                trade_date = pd.Timestamp.now(tz='Asia/Kolkata')
            if t in df_prices.columns:
                if df_prices.index.tz is None:
                    try:
                        df_prices.index = df_prices.index.tz_localize('UTC'
                            ).tz_convert('Asia/Kolkata')
                    except Exception:
                        df_prices.index = df_prices.index.tz_localize(
                            'Asia/Kolkata', ambiguous='infer')
                elif str(df_prices.index.tz) != 'Asia/Kolkata':
                    df_prices.index = df_prices.index.tz_convert('Asia/Kolkata'
                        )
                last_idx = df_prices.index[-1]
                if last_idx < trade_date:
                    new_idx = trade_date
                    if new_idx in df_prices.index:
                        df_prices.at[new_idx, t] = price
                    else:
                        new_row = pd.DataFrame(index=[new_idx], columns=
                            df_prices.columns)
                        new_row.iloc[0] = df_prices.iloc[-1].values
                        new_row.at[new_idx, t] = price
                        df_prices = pd.concat([df_prices, new_row])
                else:
                    df_prices.at[last_idx, t] = price
    if df_prices.index.tz is None:
        try:
            df_prices.index = df_prices.index.tz_localize('UTC').tz_convert(
                'Asia/Kolkata')
        except Exception:
            pass
    else:
        df_prices.index = df_prices.index.tz_convert('Asia/Kolkata')
    df_prices = df_prices.apply(pd.to_numeric, errors='coerce')
    return df_prices
