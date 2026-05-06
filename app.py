import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.data_loader import get_sector_map, load_and_sync_data
from src.metrics import calculate_log_returns, rolling_entropy, rolling_advanced_entropy
from src.bubble import detect_regime, bubble_risk_score
from src.live_data import get_live_ticker_stats, get_intraday_data, get_market_status
from src.risk_profiler import calculate_risk_metrics, classify_stock_risk, get_investor_match, get_suggested_risk
from src.regime_detection import detect_market_regime, calculate_market_breadth, REGIME_STYLES

def format_ticker(ticker):
    mapping = {
        '^NSEI': 'Nifty 50',
        '^BSESN': 'SENSEX',
        '^CNXIT': 'Nifty IT',
        '^CNXAUTO': 'Nifty Auto',
        '^CNXPHARMA': 'Nifty Pharma',
        '^CNXMETAL': 'Nifty Metal',
        '^CNXREALTY': 'Nifty Realty',
        '^CNXFMCG': 'Nifty FMCG',
        '^CNXENERGY': 'Nifty Energy',
        '^CNXINFRA': 'Nifty Infra',
        '^NSEBANK': 'Bank Nifty',
        '^CNXPSUBANK': 'Nifty PSU Bank',
        '^CNXSERVICE': 'Nifty Financial Services',
        '^CNXCONSUM': 'Nifty Consumption'
    }
    if ticker in mapping:
        return mapping[ticker]
    return ticker.replace('.NS', '').replace('.BO', '').replace('-', ' ')

st.set_page_config(page_title='Market Insights Dashboard', layout='wide',
    initial_sidebar_state='expanded')
st.markdown(
    """
<style>
    /* Hide Streamlit components */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Transparent Bordered Sidebar Navigation */
    [data-testid="stSidebar"] {
        background-color: #0E1117 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Sidebar Layout & Headers */
    .st-emotion-cache-kgp789 {
        padding-top: 1.5rem !important;
    }
    
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div:first-child h1 {
        font-size: 1.8rem !important;
        font-weight: 800 !important;
        letter-spacing: -1.2px !important;
        padding-left: 5px !important;
        margin-bottom: 2rem !important;
        color: #FFFFFF !important;
    }

    [data-testid="stSidebar"] div.row-widget.stRadio > div[role="radiogroup"] {
        flex-direction: column;
        gap: 8px;
        padding: 5px 0;
    }
    
    /* Premium Block Style Menu Items */
    [data-testid="stSidebar"] div.row-widget.stRadio > div[role="radiogroup"] > label {
        background-color: transparent !important;
        border-radius: 12px;
        padding: 14px 16px !important;
        border: 1px solid rgba(255, 255, 255, 0.03) !important;
        margin: 0 !important;
        transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
        cursor: pointer;
        display: flex;
        align-items: center;
        width: 100%;
        position: relative;
        overflow: hidden;
    }
    
    /* Hover state: background tint and subtle scaling */
    [data-testid="stSidebar"] div.row-widget.stRadio > div[role="radiogroup"] > label:hover {
        background-color: rgba(255, 255, 255, 0.04) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        transform: translateX(4px);
    }

    [data-testid="stSidebar"] div.row-widget.stRadio > div[role="radiogroup"] > label p {
        font-size: 0.95rem !important;
        font-weight: 500 !important;
        color: rgba(255, 255, 255, 0.5) !important;
        margin: 0 !important;
        transition: color 0.2s ease;
    }

    /* Hide standard radio indicators COMPLETELY - targeting multiple possible Streamlit selectors */
    [data-testid="stSidebar"] div.row-widget.stRadio div[data-testid="stRadioButtonMarker"],
    [data-testid="stSidebar"] div.row-widget.stRadio div[role="radiogroup"] label div:first-child:not([data-testid="stMarkdownContainer"]) {
        display: none !important;
        width: 0 !important;
        height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
    }

    /* Selected state: Red Highlight & Accent Bar */
    [data-testid="stSidebar"] div.row-widget.stRadio label[data-baseweb="radio"]:has(input:checked) {
        background-color: rgba(255, 75, 75, 0.12) !important;
        border: 1px solid rgba(255, 75, 75, 0.1) !important;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.2);
    }
    
    /* True Left Accent Bar for Active Section */
    [data-testid="stSidebar"] div.row-widget.stRadio label[data-baseweb="radio"]:has(input:checked)::before {
        content: "";
        position: absolute;
        left: 0;
        top: 0;
        height: 100%;
        width: 4px;
        background-color: #FF4B4B;
        box-shadow: 2px 0 12px rgba(255, 75, 75, 0.6);
        z-index: 10;
    }
    
    [data-testid="stSidebar"] div.row-widget.stRadio label[data-baseweb="radio"]:has(input:checked) p {
        color: #FF4B4B !important;
        font-weight: 700 !important;
        letter-spacing: 0.2px;
    }
    
    /* Navigation Label Header */
    .nav-header {
        color: rgba(255, 255, 255, 0.3);
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 12px;
        margin-top: 10px;
        padding-left: 8px;
    }
    
    /* Active "Pressed" feel on click */
    [data-testid="stSidebar"] div.row-widget.stRadio > div[role="radiogroup"] > label:active {
        transform: scale(0.97);
    }
    
    /* Improved block containers */
    .block-container {
        padding-top: 2rem !important;
    }
    
    /* Custom Styling for Dataframes */
    .stDataFrame {
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
    }
    
    /* Metric Card Styling */
    [data-testid="stMetricValue"] {
        color: #FFFFFF;
        font-size: 2rem;
    }

    /* --- Hero Landing Page Styling --- */
    .hero-container {
        text-align: center;
        padding: 80px 20px;
        max-width: 1000px;
        margin: 0 auto;
    }

    .hero-title {
        font-size: 4.5rem !important;
        font-weight: 800 !important;
        background: linear-gradient(135deg, #FF4B4B 0%, #FF8F8F 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem !important;
        letter-spacing: -2px !important;
        line-height: 1.1 !important;
    }

    .hero-subtitle {
        font-size: 1.25rem !important;
        color: rgba(255, 255, 255, 0.6) !important;
        margin-bottom: 3rem !important;
        font-weight: 400 !important;
        letter-spacing: 0.5px;
    }

    .feature-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 20px;
        margin-top: 4rem;
    }

    .feature-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 24px;
        border-radius: 20px;
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
    }

    .feature-card:hover {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 75, 75, 0.3);
        transform: translateY(-5px);
    }

    .feature-card h4 {
        color: #FF4B4B !important;
        margin-bottom: 8px !important;
        font-size: 1.1rem !important;
    }

    .feature-card p {
        color: rgba(255, 255, 255, 0.5) !important;
        font-size: 0.85rem !important;
        line-height: 1.4 !important;
    }
</style>
"""
    , unsafe_allow_html=True)


@st.cache_data(show_spinner=False, ttl=3600)
def select_best_volatility_model_cached(vol_token, _returns_series,
    annualize_factor):
    from src.advanced_models import get_best_volatility_model
    return get_best_volatility_model(_returns_series, annualize_factor=
        annualize_factor)


@st.cache_data(show_spinner=False, ttl=3600)
def calculate_advanced_entropy_cached(data_id, _df_returns, window, method,
    rmt, step):
    return rolling_advanced_entropy(_df_returns, window=window, method=
        method, rmt_filter=rmt, step=step)


@st.cache_resource
def run_startup_diagnostics():
    try:
        from src.diagnostics import get_system_report
        report = get_system_report()
        print('\n' + '=' * 50)
        print(' 🚀 SYSTEM DIAGNOSTICS (STARTUP)')
        print(f"    Timestamp: {report.get('Timestamp', 'N/A')}")
        db = report.get('Database', {})
        print(f"    Database:  {db.get('status')} - {db.get('message', '')}")
        api = report.get('API', {})
        print(f"    API:       {api.get('status')} - {api.get('message', '')}")
        deps = report.get('Dependencies', {})
        missing = [k for k, v in deps.items() if v == 'MISSING']
        if missing:
            print(f"    WARNING: Missing Dependencies: {', '.join(missing)}")
        else:
            print('    Dependencies: ALL OK')
        print('=' * 50 + '\n')
    except Exception as e:
        print(f'Startup diagnostic failed: {e}')
    return True


run_startup_diagnostics()
if 'page' not in st.session_state:
    st.session_state['page'] = 'home'


def navigate_to(page):
    st.session_state['page'] = page
    st.rerun()


def show_dashboard():
    col1, col2 = st.columns([1, 5])
    with col1:
        if st.button('← Home'):
            navigate_to('home')
    st.sidebar.title('Navigation')
    current_mode = st.session_state.get('selection_mode', 'By Sector')
    current_intraday = st.session_state.get('use_intraday_data', False)
    sections = ['Live Monitor', 'Volatility Analysis']
    if current_mode == 'By Sector':
        sections.append('Correlation Structure')
    if not current_intraday:
        sections.append('Advanced Entropy')
    sections.extend(['Bubble Scanner', 'Risk Profiler'])
    if current_intraday:
        sections.append('Regime Analysis')
    if 'active_section' not in st.session_state:
        st.session_state['active_section'] = sections[0]
    current_active = st.session_state['active_section']
    if not any(current_active in s for s in sections):
        st.session_state['active_section'] = [s for s in sections if 
            current_active in s][0] if any(current_active in s for s in
            sections) else sections[0]
    elif current_active not in sections:
        for s in sections:
            if current_active in s:
                st.session_state['active_section'] = s
                break
    st.sidebar.markdown('<div class="nav-header">Main Menu Navigation</div>',
        unsafe_allow_html=True)
    active_section = st.sidebar.radio('Menu', sections, index=sections.
        index(st.session_state['active_section']) if st.session_state[
        'active_section'] in sections else 0, label_visibility='collapsed')
    st.session_state['active_section'] = active_section
    st.sidebar.divider()
    with st.sidebar.expander('⚙️ Configuration', expanded=True):
        st.subheader('Data Settings')
        sector_map = get_sector_map()
        all_tickers = sorted(list(set([t for tickers in sector_map.values() for
            t in tickers])))
        sector_list = list(sector_map.keys())
        mode = st.radio('Selection Mode', ['By Sector', 'Manual Tickers'],
            key='selection_mode')
        selected_tickers = []
        if mode == 'By Sector':
            selected_sectors = st.multiselect('Select Sectors', sector_list,
                default=[])
            if selected_sectors:
                possible_tickers = sorted(list(set([t for s in selected_sectors for t in sector_map.get(s, [])])))
                selected_tickers = st.multiselect('Select Specific Companies', 
                    possible_tickers, default=possible_tickers, 
                    format_func=format_ticker,
                    help='Filter specific companies from the chosen sectors.')
        else:
            selected_tickers = st.multiselect('Select Tickers',
                all_tickers, default=[], format_func=format_ticker)

        use_intraday = st.checkbox('Enable Live Intraday Data', help=
            'Fetches minute-level data. Limited history availability.', key
            ='use_intraday_data')
        interval = '1d'
        if use_intraday:
            interval = st.selectbox('Interval', ['1m', '2m', '5m', '15m',
                '30m', '60m'], index=2)
            if interval == '1m':
                period_options = ['1d', '5d']
            else:
                period_options = ['1d', '5d', '1mo']
        else:
            period_options = ['1d', '5d', '1mo', '3mo', '6mo', '1y', '2y',
                '5y', '10y', 'ytd', 'max']
        date_range = st.selectbox('Period', period_options, index=5 if not
            use_intraday else 0)
        if use_intraday:
            st.session_state['b_thresh'] = 0.03
            st.session_state['c_thresh'] = -0.03
        else:
            st.session_state['b_thresh'] = 0.2
            st.session_state['c_thresh'] = -0.15
    
    # Updated config hash to include specific ticker selection
    config_hash = f"{mode}-{selected_tickers}-{use_intraday}-{interval}-{date_range}"
    
    if st.session_state.get('last_config_hash') != config_hash:
        st.session_state['run'] = False
        st.session_state['last_config_hash'] = config_hash
        
    if st.sidebar.button('🚀 Run Analysis', type='primary',
        use_container_width=True):
        st.session_state['run'] = True
    df_prices = pd.DataFrame()
    df_returns = pd.DataFrame()
    annualize_factor = 1.0
    freq_label = 'Daily'
    if st.session_state.get('run', False) and selected_tickers:
        tickers_to_fetch = list(selected_tickers)
        sector_benchmarks = ['^NSEI', '^NSEBANK', '^CNXIT', '^CNXAUTO',
            '^CNXPHARMA', '^CNXFMCG', '^CNXENERGY', '^CNXMETAL',
            '^CNXINFRA', '^CNXREALTY']
        for b in sector_benchmarks:
            if b not in tickers_to_fetch:
                tickers_to_fetch.append(b)
        selected_tickers_str = '-'.join(sorted(selected_tickers))
        data_id = f'{selected_tickers_str}-{date_range}-{interval}'
        try:
            df_prices = load_and_sync_data(tickers_to_fetch, period=
                date_range, interval=interval)
            if df_prices.empty:
                st.error(
                    'No data found! Please check your internet connection or try different tickers.'
                    )
                st.session_state['run'] = False
            else:
                if interval == '1d':
                    annualize_factor = np.sqrt(252)
                    freq_label = 'Daily'
                else:
                    minutes_per_day = 375
                    if interval == '1m':
                        bars_per_day = minutes_per_day
                    elif interval == '2m':
                        bars_per_day = minutes_per_day / 2
                    elif interval == '5m':
                        bars_per_day = minutes_per_day / 5
                    elif interval == '15m':
                        bars_per_day = minutes_per_day / 15
                    elif interval == '30m':
                        bars_per_day = minutes_per_day / 30
                    elif interval == '60m' or interval == '1h':
                        bars_per_day = minutes_per_day / 60
                    else:
                        bars_per_day = 1
                    annualize_factor = np.sqrt(252 * bars_per_day)
                    freq_label = f'Intraday ({interval})'
                valid_cols = [col for col in df_prices.columns if df_prices
                    [col].count() >= 5]
                df_prices = df_prices[valid_cols]
                if not df_prices.empty:
                    df_returns = calculate_log_returns(df_prices)
                else:
                    st.error('No valid data found (insufficient points).')
                    st.session_state['run'] = False
        except Exception as e:
            st.error(f'Something went wrong during data loading: {e}')
            st.session_state['run'] = False

    def show_run_reminder(feature_name):
        st.header(feature_name)
        st.info(
            "👈 Please configure your tickers/sector in the sidebar and click **'Run Analysis'** to view this section."
            )
        if st.button('🚀 Click here to Run Analysis Now', key=
            f'run_btn_{feature_name}'):
            st.session_state['run'] = True
            st.rerun()
    if active_section == 'Live Monitor':
        with st.expander('💡 Learn about this feature'):
            st.markdown(
                """
                ### Real-Time Market Monitor
                This section provides a live view of the market using minute-level and tick data.
                
                **Technical Insights:**
                - **Log Returns**: Unlike simple percentage changes, log returns are time-additive and symmetric for gains and losses, which is crucial for statistical modeling.
                  $$r_t = \\ln\\left(\\frac{P_t}{P_{t-1}}\\right)$$
                - **Intraday Volatility**: This tool tracks the standard deviation of these log returns over a rolling 1-hour window.
                
                **Usage Scenario:**
                - *Day Trading*: Enable 'Live Intraday Data' in the sidebar and watch for orange **Volatility Spikes**. A spike above current averages often signals a sudden price breakout or institutional volume entry.
            """
                )
        if df_prices.empty:
            show_run_reminder('Real-Time Market Monitor')
        else:
            st.header('Real-Time Market Monitor ')
        status = get_market_status()
        status_color = 'green' if 'Open' in status else 'red'
        st.markdown(f'### Market Status: :{status_color}[{status}]')
        st.subheader('Live Ticker Dashboard')
        if st.button('Refresh Live Data'):
            st.rerun()
        live_tickers = selected_tickers[:10]
        if len(selected_tickers) > 10:
            st.caption(
                f"Showing live data for first 10 tickers: {', '.join(live_tickers)}..."
                )
        df_live = get_live_ticker_stats(live_tickers)
        if not df_live.empty:
            cols = st.columns(4)
            for idx, row in df_live.iterrows():
                col = cols[idx % 4]
                try:
                    p_val = float(row['Price'])
                    c_val = float(row['Change'])
                    cp_val = float(row['Change %'])
                    col.metric(label=row['Ticker'], value=f'₹{p_val:,.2f}',
                        delta=f'{c_val:+.2f} ({cp_val:+.2f}%)')
                except (ValueError, TypeError):
                    col.metric(label=row['Ticker'], value='N/A', delta=None)
            with st.expander('View Full Live Table'):
                st.dataframe(df_live.style.format({'Price': '{:.2f}',
                    'Change': '{:.2f}', 'Change %': '{:.2f}%', 'Volume':
                    '{:,.0f}'}), use_container_width=True)
        else:
            st.warning(
                'Could not fetch live data. Market might be closed or API limited.'
                )
        st.divider()
        if use_intraday:
            st.subheader(f'Intraday Volatility Monitor ({interval} Interval)')
            intra_ticker = st.selectbox('Select Ticker for Intraday View',
                selected_tickers, key='intra_select', format_func=format_ticker)
            if intra_ticker:
                with st.spinner(f'Fetching intraday data for {intra_ticker}...'
                    ):
                    df_intra = get_intraday_data(intra_ticker, interval=
                        interval, period=date_range)
                if not df_intra.empty:
                    if 'Close' in df_intra.columns:
                        series_intra = df_intra['Close']
                    elif isinstance(df_intra.columns, pd.MultiIndex):
                        try:
                            if intra_ticker in df_intra.columns.levels[0]:
                                series_intra = df_intra[intra_ticker]['Close']
                            else:
                                series_intra = df_intra.xs('Close', axis=1,
                                    level=1).iloc[:, 0]
                        except Exception:
                            series_intra = df_intra.iloc[:, 0]
                    else:
                        series_intra = df_intra.iloc[:, 0]
                    series_intra.name = str(intra_ticker)
                    rets_intra = series_intra.pct_change().dropna()
                    vol_window = (12 if '5m' in interval else 60 if '1m' in
                        interval else 10)
                    vol_intra_1h = rets_intra.rolling(window=vol_window).std(
                        ) * np.sqrt(vol_window * 7) * 100
                    fig_intra = px.line(pd.DataFrame(series_intra), title=
                        f'{intra_ticker} - Price Action ({date_range} @ {interval})'
                        )
                    fig_intra.update_layout(template='plotly_dark',
                        xaxis_title='Time (IST)', yaxis_title='Price')
                    st.plotly_chart(fig_intra, use_container_width=True)
                    fig_vol_intra = px.area(pd.DataFrame(vol_intra_1h),
                        title=
                        f'{intra_ticker} - Volatility Spike Monitor (Rolling Window)'
                        , color_discrete_sequence=['orange'])
                    fig_vol_intra.update_layout(template='plotly_dark',
                        xaxis_title='Time (IST)', yaxis_title='Volatility %')
                    st.plotly_chart(fig_vol_intra, use_container_width=True)
                else:
                    st.info('No intraday data available right now.')
        else:
            st.info(
                "Enable 'Live Intraday Data' in the sidebar to view the Intraday Volatility Monitor."
                )
    if active_section == 'Volatility Analysis':
        with st.expander('💡 Learn about this feature'):
            st.markdown(
                """
                ### Volatility Analysis & Forecasting
                Financial markets exhibit **Volatility Clustering**, where large returns are followed by large returns. Our engine evaluates multiple models to find the one that best fits the current market "pulse" using Mean Squared Error (MSE) comparison.

                **1. Standard GARCH(1,1)**:
                - **Concept**: The benchmark model for capturing linear volatility clustering. It predicts current variance ($\\sigma_t^2$) based on the long-term average ($\\omega$), yesterday's shock ($\\epsilon_{t-1}^2$), and yesterday's variance ($\\sigma_{t-1}^2$).
                  $$\\sigma_t^2 = \\omega + \\alpha \\epsilon_{t-1}^2 + \\beta \\sigma_{t-1}^2$$

                **2. GJR-GARCH (Asymmetric)**:
                - **Concept**: Models the **"leverage effect"**—the observation that negative shocks (bad news) increase volatility more than positive shocks of the same size.
                - **Formula**: Adds an indicator term $I$ that activates (1) when $\\epsilon_{t-1} < 0$.
                  $$\\sigma_t^2 = \\omega + (\\alpha + \\gamma I_{t-1}) \\epsilon_{t-1}^2 + \\beta \\sigma_{t-1}^2$$

                **3. Hybrid GARCH-SVR (Machine Learning Residuals)**:
                - **Concept**: A two-step booster. First, it runs a standard GARCH. Then, it uses **Support Vector Regression (SVR)** to learn the patterns in the error (residuals) that GARCH missed.
                - **Logic**: $\\sigma_{\\text{Final}} = \\sigma_{\\text{GARCH}} + \\text{SVR}(\\text{Resid})$.

                **4. Hybrid GARCH-RF (Non-Linear Transitions)**:
                - **Concept**: Similar to SVR but utilizes **Random Forests (RF)** as the residual learner. RFs are excellent at catching non-linear "regime shifts" in the residuals.

                **5. EWMA (Exponentially Weighted Moving Average)**:
                - **Concept**: A highly reactive model that uses a decay factor ($\\lambda$) to weight recent returns more heavily than older ones.
                - **Formula**: $\\sigma_t^2 = (1-\\lambda)r_{t-1}^2 + \\lambda \\sigma_{t-1}^2$.

                **Usage Scenario**:
                - *Portfolio Protection*: Check the **Model Summary** table. If a stock triggers the **GJR-GARCH** or **Hybrid** models with a rising forecast, it indicates the market is becoming increasingly sensitive to shocks.
            """
                )
        if df_prices.empty:
            show_run_reminder('Volatility Analysis')
        else:
            best_series, best_name = None, None
            st.header(
                f'Volatility Analysis ({freq_label}) - Best Model Auto-Selection'
                )
            st.markdown(
                f'Automatically selects the most accurate volatility model. **Annualization Factor:** {annualize_factor:.2f} (based on {freq_label} data).'
                )
            col_vol_1, col_vol_2 = st.columns([3, 1])
            with col_vol_1:
                vol_ticker = st.selectbox('Select Ticker for Detailed Analysis'
                    , df_returns.columns, format_func=format_ticker)
            with col_vol_2:
                vol_forecast_horizon = st.slider('Forecast Horizon (Days)',
                    5, 30, 5, key='vol_forecast_horizon')
            if vol_ticker:
                series_ret = df_returns[vol_ticker]
                if series_ret.isnull().all() or series_ret.nunique() <= 1:
                    st.error(f'Insufficient data for {vol_ticker}.')
                else:
                    try:
                        vol_token = f'{data_id}-{vol_ticker}'
                        best_name, best_series, rec_summary = (
                            select_best_volatility_model_cached(vol_token,
                            series_ret, annualize_factor))
                        if best_series is None or best_series.isnull().all():
                            st.warning('Could not calculate volatility.')
                        else:
                            st.success(f'Best Fitting Model: **{best_name}**')
                            try:
                                from src.forecasting import forecast_volatility
                                fcast_vol = forecast_volatility(df_returns[
                                    vol_ticker], best_name, horizon=
                                    vol_forecast_horizon, annualize_factor=
                                    annualize_factor)
                            except Exception as e:
                                st.warning(f'Forecast generation failed: {e}')
                                fcast_vol = pd.Series([np.nan] *
                                    vol_forecast_horizon)
                            df_plot = best_series.to_frame(name='Volatility')
                            date_col = df_plot.index.name or 'Date'
                            df_plot = df_plot.reset_index()
                            if date_col not in df_plot.columns:
                                df_plot.columns = ['Date', 'Volatility']
                                date_col = 'Date'
                            fig_vol = go.Figure()
                            fig_vol.add_trace(go.Scatter(x=df_plot[date_col
                                ], y=df_plot['Volatility'], mode='lines',
                                name=f'Historical ({best_name})', line=dict
                                (color='#00CC96')))
                            if not fcast_vol.isnull().all():
                                last_date = df_plot[date_col].iloc[-1]
                                last_hist_val = df_plot['Volatility'].iloc[-1]
                                x_fcast = [last_date] + list(fcast_vol.index)
                                y_fcast = [last_hist_val] + list(fcast_vol.
                                    values)
                                fig_vol.add_trace(go.Scatter(x=x_fcast, y=
                                    y_fcast, mode='lines+markers', name=
                                    f'Forecast ({best_name}, {vol_forecast_horizon}d)'
                                    , line=dict(dash='dot', color='orange')))
                            fig_vol.update_layout(title=
                                f'Annualized Volatility Analysis - {vol_ticker} ({best_name})'
                                , xaxis_title='Date', yaxis_title=
                                'Volatility (%)', template='plotly_dark',
                                legend=dict(orientation='h', yanchor=
                                'bottom', y=1.02, xanchor='right', x=1))
                            st.plotly_chart(fig_vol, use_container_width=True)
                            with st.expander('Model Performance Metrics'):
                                st.markdown(rec_summary)
                    except Exception as e:
                        st.error(f'Error computing models: {str(e)}')
            st.divider()
            st.subheader('Batch Analysis: Best Models Summary')
            st.markdown(
                'Run the model selection algorithm across **all selected tickers** to compare volatilities.'
                )
            if st.button('Analyze All Selected Tickers'):
                results = []
                progress_bar = st.progress(0)
                status_text = st.empty()
                total_tickers = len(df_returns.columns)
                for i, ticker in enumerate(df_returns.columns):
                    progress_bar.progress((i + 1) / total_tickers)
                    status_text.text(
                        f'Processing {ticker} ({i + 1}/{total_tickers})...')
                    series_ret = df_returns[ticker]
                    if series_ret.count() < 5:
                        results.append({'Ticker': ticker, 'Best Model':
                            'Insufficient Data', 'Details': 'N/A'})
                        continue
                    try:
                        from src.advanced_models import get_best_volatility_model
                        best_name, _, summary_text = get_best_volatility_model(
                            series_ret, annualize_factor=annualize_factor)
                        results.append({'Ticker': ticker, 'Best Model':
                            best_name, 'Details': summary_text.split('\n')[0]})
                    except Exception as e:
                        results.append({'Ticker': ticker, 'Best Model':
                            'Error', 'Details': str(e)})
                progress_bar.empty()
                status_text.empty()
                df_batch = pd.DataFrame(results)
                st.dataframe(df_batch, use_container_width=True)
                csv = df_batch.to_csv(index=False).encode('utf-8')
                st.download_button('Download Summary CSV', csv,
                    'volatility_model_summary.csv', 'text/csv')
    if active_section == 'Correlation Structure':
        with st.expander('💡 Learn about this feature'):
            st.markdown(
                """
                ### Market Correlation Structure
                True diversification requires holding assets that don't move in lockstep. This section identifies hidden dependencies in your portfolio.
                
                **Technical Insights:**
                - **Pearson Correlation**: Measures the linear dependency between asset returns.
                  $$\\rho_{X,Y} = \\frac{\\text{Cov}(X,Y)}{\\sigma_X \\sigma_Y}$$
                - **RMT Filtering**: Standard correlation matrices contain "noise" from random price actions. We use **Random Matrix Theory** and the Marčenko-Pastur distribution to filter out eigenvalues that aren't statistically significant.
                  $$\\lambda_{\\text{noise}} \\in \\left[ \\sigma^2(1-\\sqrt{1/Q})^2, \\sigma^2(1+\\sqrt{1/Q})^2 \\right]$$
                
                **Usage Scenario:**
                - *Diversification Check*: If two stocks have a correlation above 0.8, buying both doubles your risk without increasing diversification. Aim for low-correlation pairs (< 0.3) for a resilient portfolio.
            """
                )
        if df_prices.empty:
            show_run_reminder('Correlation Structure')
        else:
            st.header('Correlation Structure')
            st.markdown(
                '🔍 **Market Map**: This heatmap shows the average correlation between different sectors. **Click any cell** to drill down into company-level details.'
                )
            INDEX_TO_SECTOR_MAP = {'^NSEBANK': 'Banking & Finance',
                '^CNXIT': 'Technology (IT)', '^CNXENERGY':
                'Energy, Oil & Gas', '^CNXAUTO': 'Automobile', '^CNXFMCG':
                'FMCG', '^CNXPHARMA': 'Pharma & Healthcare', '^CNXMETAL':
                'Metals & Mining', '^CNXREALTY': 'Cement & Construction',
                '^CNXINFRA': 'Capital Goods, Defense & Infra'}
            active_sector_tickers = {}
            for s, t_list in sector_map.items():
                if s == 'Indices':
                    continue
                stocks = [t for t in t_list if t in df_returns.columns]
                benchmark = [idx for idx, sec in INDEX_TO_SECTOR_MAP.items(
                    ) if sec == s and idx in df_returns.columns]
                combined = list(set(stocks + benchmark))
                if combined:
                    active_sector_tickers[s] = combined

            display_sectors = sorted(list(active_sector_tickers.keys()))
            if len(display_sectors) < 1:
                st.warning(
                    'Please select at least one ticker per sector to visualize the Market Map.'
                    )
            else:
                display_sectors = sorted(list(active_sector_tickers.keys()))
                n_sec = len(display_sectors)
                sec_sec_matrix = pd.DataFrame(index=display_sectors,
                    columns=display_sectors, dtype=float)
                full_corr = df_returns.corr()
                for s1 in display_sectors:
                    for s2 in display_sectors:
                        t1_list = active_sector_tickers[s1]
                        t2_list = active_sector_tickers[s2]
                        sub_corr = full_corr.loc[t1_list, t2_list]
                        if s1 == s2:
                            if len(t1_list) > 1:
                                val = sub_corr.where(np.triu(np.ones(
                                    sub_corr.shape), k=1).astype(bool)).stack(
                                    ).mean()
                            else:
                                val = 1.0
                        else:
                            val = sub_corr.stack().mean()
                        sec_sec_matrix.loc[s1, s2] = val
                fig_sec = px.imshow(sec_sec_matrix, labels=dict(x=
                    'Sector B', y='Sector A', color='Correlation'),
                    color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                    text_auto='.2f', title=
                    'Inter-Sector Connectivity (Market Map)')
                fig_sec.update_layout(template='plotly_dark', height=600,
                    xaxis_tickangle=-45, xaxis=dict(type='category'), yaxis
                    =dict(type='category'), plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)')
                sec_event = st.plotly_chart(fig_sec, use_container_width=
                    True, on_select='rerun', key='sector_heatmap')
                sel_s1, sel_s2 = None, None
                if sec_event and 'selection' in sec_event and sec_event[
                    'selection']['points']:
                    pt = sec_event['selection']['points'][0]
                    sel_s1 = pt.get('y')
                    sel_s2 = pt.get('x')
                st.markdown('---')
                st.caption(
                    '**Customize Comparison**: Select specific sectors or pick individual companies to drill down.'
                    )
                col_sel_1, col_sel_2 = st.columns(2)
                with col_sel_1:
                    sel_s1 = st.selectbox('Sector A (Rows):',
                        display_sectors, index=display_sectors.index(sel_s1
                        ) if sel_s1 in display_sectors else 0)
                    custom_t1 = st.multiselect('Pick Companies A (Optional):',
                        sorted(active_sector_tickers[sel_s1]), key='custom_t1', 
                        format_func=format_ticker,
                        help='If selected, overrides Sector A stocks.')
                with col_sel_2:
                    sel_s2 = st.selectbox('Sector B (Cols):',
                        display_sectors, index=display_sectors.index(sel_s2
                        ) if sel_s2 in display_sectors else 0)
                    custom_t2 = st.multiselect('Pick Companies B (Optional):',
                        sorted(active_sector_tickers[sel_s2]), key='custom_t2', 
                        format_func=format_ticker,
                        help='If selected, overrides Sector B stocks.')
                st.divider()
                st.subheader(
                    f"📈 Zoom In: {sel_s1 if not custom_t1 else 'Custom A'} vs {sel_s2 if not custom_t2 else 'Custom B'}"
                    )
                tickers_1 = custom_t1 if custom_t1 else active_sector_tickers[
                    sel_s1]
                tickers_2 = custom_t2 if custom_t2 else active_sector_tickers[
                    sel_s2]
                labels_1 = [t.replace('.NS', '').replace('.BO', '') for t in
                    tickers_1]
                labels_2 = [t.replace('.NS', '').replace('.BO', '') for t in
                    tickers_2]
                zoom_corr = full_corr.loc[tickers_1, tickers_2]
                col_z1, col_z2 = st.columns([2, 1])
                with col_z1:
                    fig_zoom = px.imshow(zoom_corr, x=labels_2, y=labels_1,
                        color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                        text_auto='.2f', title=
                        f'Company Correlation: {sel_s1} x {sel_s2}')
                    fig_zoom.update_layout(template='plotly_dark', height=
                        500, xaxis=dict(type='category'), yaxis=dict(type=
                        'category'))
                    st.plotly_chart(fig_zoom, use_container_width=True)
                with col_z2:
                    avg_zoom = zoom_corr.stack().mean(
                        ) if sel_s1 != sel_s2 else sec_sec_matrix.loc[
                        sel_s1, sel_s2]

                    if not zoom_corr.empty:
                        if sel_s1 == sel_s2:
                            upper = zoom_corr.where(np.triu(np.ones(
                                zoom_corr.shape), k=1).astype(bool)).stack()
                            if not upper.empty:
                                top_pair = upper.idxmax()
                                top_val = upper.max()
                                st.write(
                                    f'**Tightest Internal Link:** {top_pair[0]} & {top_pair[1]} ({top_val:.2f})'
                                    )
                        else:
                            top_pair = zoom_corr.stack().idxmax()
                            top_val = zoom_corr.stack().max()
                            st.write(
                                f'**Strongest Cross-Link:** {top_pair[0]} & {top_pair[1]} ({top_val:.2f})'
                                )
                st.divider()
                with st.expander(
                    '🌐 View Full Global Correlation Matrix (All Selected Tickers)'
                    ):
                    global_tickers = sorted(full_corr.columns, key=lambda x:
                        (x.startswith('^'), x))
                    full_corr_sorted = full_corr.loc[global_tickers,
                        global_tickers]
                    global_labels = [t.replace('.NS', '').replace('.BO', ''
                        ) for t in global_tickers]
                    fig_global = px.imshow(full_corr_sorted, x=
                        global_labels, y=global_labels, text_auto='.2f',
                        aspect='auto', color_continuous_scale='RdBu_r',
                        zmin=-1, zmax=1)
                    fig_global.update_layout(template='plotly_dark', xaxis=
                        dict(type='category'), yaxis=dict(type='category'))
                    st.plotly_chart(fig_global, use_container_width=True)
    if active_section == 'Advanced Entropy':
        with st.expander('💡 Learn about this feature'):
            st.markdown(
                """
                ### Advanced Market Entropy
                Entropy measures the structural complexity and randomness of the market. High entropy represents a diverse, stable market, while low entropy indicates high synchronization (fragility).
                
                **Layer 1 — Structural Entropy (Extend Almog & Shmueli)**:
                - **Method**: Detect communities using Louvain or Spectral clustering.
                - **Definition**: Let $p_k$ be the fraction of nodes in community $k$.
                  $$H_{\\text{struct}}(t) = -\\sum p_k \\log p_k$$
                - **Interpretation**: **Low Entropy** $\\rightarrow$ Synchronized market; **High Entropy** $\\rightarrow$ Diversified market.

                **Layer 2 — Spectral / von Neumann Entropy**:
                - **Definition**: Using eigenvalues ($\\lambda_i$) of the correlation matrix, let $p_i = \\lambda_i / \\sum \\lambda_i$.
                  $$H_{\\text{spectral}}(t) = -\\sum p_i \\log p_i$$
                - **Interpretation**: High values indicate **market mode dominance** during crises (eigenvalue condensation).

                **Layer 3 — Persistent Entropy (Topological)**:
                - **Method**: 
                  1. Convert correlation to distance: $d_{ij} = \\sqrt{2(1 - C_{ij})}$
                  2. Build Vietoris–Rips filtration $\\rightarrow$ Compute persistence diagram ($H_0, H_1$).
                  3. Lifetimes: $l_i$ $\\rightarrow$ Normalize: $p_i = l_i / \\sum l_i$.
                  $$H_{\\text{topo}}(t) = -\\sum p_i \\log p_i$$
                - **Interpretation**: Significant drops signal **structural collapse** or topological phase shifts.
            """
                )
        if df_prices.empty:
            show_run_reminder('Market Entropy')
        else:
            st.header('Market Entropy (Info Complexity)')
            st.markdown(
                'Advanced market-wide entropy layers based on correlation structures.'
                )
            col_ent_1, col_ent_2 = st.columns([1, 2])
            with col_ent_1:
                default_window = 20 if use_intraday else 60
                window = st.slider('Rolling Window', 5, 200, default_window,
                    help=
                    'Number of observations to use for each correlation matrix.'
                    )
                ent_step = st.slider('Calculation Stride (Step)', 1, 10, 1,
                    help=
                    'Higher stride speeds up calculation by skipping days (uses forward-fill).'
                    )
            with col_ent_2:
                col_sub_1, col_sub_2 = st.columns(2)
                with col_sub_1:
                    ent_forecast_ticker = st.selectbox(
                        'Forecast Ticker (Optional)', [None] + list(
                        df_returns.columns), index=0, format_func=lambda x: format_ticker(x) if x else 'None')
                with col_sub_2:
                    ent_horizon = st.slider('Entropy Forecast Horizon', 0, 
                        30, 5)
            ent_method = st.radio('Entropy Layer', [
                'Structural (Network Diversity)',
                'Spectral (Eigenvalue Diversity)',
                'Persistent (Topological Complexity)'], horizontal=True)
            use_rmt = st.toggle('Apply RMT Filtering (Noise Reduction)',
                value=True)
            method_map = {'Structural (Network Diversity)': 'structural',
                'Spectral (Eigenvalue Diversity)': 'spectral',
                'Persistent (Topological Complexity)': 'persistent'}
            method_key = method_map[ent_method]
            if st.button(f'Run {ent_method} Analysis', type='primary'):
                if len(df_returns.columns) < 2:
                    st.error('Advanced Entropy requires at least 2 tickers.')
                else:
                    p_bar = st.progress(0)
                    status = st.empty()

                    def update_p(p):
                        p_bar.progress(p)
                        status.text(f'Computing {ent_method}: {p:.1%}')
                    ent_results = calculate_advanced_entropy_cached(data_id,
                        df_returns, window, method_key, use_rmt, ent_step)
                    p_bar.empty()
                    status.empty()
                    st.session_state[f'adv_ent_{method_key}'] = ent_results
                    st.session_state[f'adv_ent_label_{method_key}'
                        ] = ent_method
                    st.session_state[f'adv_ent_params_{method_key}'
                        ] = f'Window={window}, Stride={ent_step}, RMT={use_rmt}'
            state_key = f'adv_ent_{method_key}'
            if state_key in st.session_state:
                ent_data = st.session_state[state_key]
                label = st.session_state.get(f'adv_ent_label_{method_key}',
                    ent_method)
                params = st.session_state.get(f'adv_ent_params_{method_key}',
                    '')
                if ent_data.isnull().all():
                    st.warning(f'Insufficient data for {label}.')
                else:
                    fig_ent = go.Figure()
                    fig_ent.add_trace(go.Scatter(x=ent_data.index, y=
                        ent_data.values, name=f'Global Market {label}',
                        line=dict(color='#636EFA', width=3)))
                    if (ent_forecast_ticker and 'ent_shannon' in st.
                        session_state):
                        try:
                            ticker_ent = st.session_state['ent_shannon'][
                                ent_forecast_ticker]
                            fig_ent.add_trace(go.Scatter(x=ticker_ent.index,
                                y=ticker_ent.values, name=
                                f'{ent_forecast_ticker} Shannon', line=dict
                                (color='gray', dash='dash')))
                        except Exception:
                            pass
                    if ent_horizon > 0:
                        try:
                            from src.forecasting import forecast_generic_timeseries
                            clean_ent = ent_data.dropna()
                            if not clean_ent.empty:
                                fcast = forecast_generic_timeseries(clean_ent,
                                    horizon=ent_horizon, method='arima')
                                if not fcast.isnull().all():
                                    x_fcast = [clean_ent.index[-1]] + list(
                                        fcast.index)
                                    y_fcast = [clean_ent.iloc[-1]] + list(fcast
                                        .values)
                                    fig_ent.add_trace(go.Scatter(x=x_fcast,
                                        y=y_fcast, mode='lines+markers',
                                        name='Forecast', line=dict(dash=
                                        'dot', color='orange')))
                        except Exception:
                            pass
                    fig_ent.update_layout(title=
                        f'Market {label} ({params})', xaxis_title='Date',
                        yaxis_title='Entropy')
                    st.plotly_chart(fig_ent, use_container_width=True)
            else:
                st.info(f"Click 'Calculate {ent_method}' to view results.")
            st.divider()
            st.subheader('Base Entropy Metrics (Per Ticker)')
            if st.button('Calculate Base Shannon/Permutation Entropy'):
                with st.spinner('Crunching Base Metrics...'):
                    ent_shannon = pd.DataFrame()
                    ent_perm = pd.DataFrame()
                    for col in df_returns.columns:
                        ent_shannon[col] = rolling_entropy(df_returns[col],
                            window=window, method='shannon')
                        ent_perm[col] = rolling_entropy(df_returns[col],
                            window=window, method='permutation')
                    st.session_state['ent_shannon'] = ent_shannon
                    st.session_state['ent_perm'] = ent_perm
            if ('ent_shannon' in st.session_state and 'ent_perm' in st.
                session_state):
                ent_shannon = st.session_state['ent_shannon']
                ent_perm = st.session_state['ent_perm']

                def plot_entropy(data, title, forecast_ticker, horizon):
                    if data.isnull().all().all():
                        st.warning(f'Not enough data for {title}.')
                        return
                    if forecast_ticker and forecast_ticker in data.columns:
                        long_data = data[[forecast_ticker]].reset_index().melt(
                            id_vars=data.index.name or 'Date', var_name=
                            'Ticker', value_name='Entropy')
                    else:
                        long_data = data.reset_index().melt(id_vars=data.
                            index.name or 'Date', var_name='Ticker',
                            value_name='Entropy')
                    x_c = data.index.name or 'index'
                    if x_c not in long_data.columns:
                        long_data = long_data.rename(columns={long_data.
                            columns[0]: 'Date'})
                        x_c = 'Date'
                    fig = px.line(long_data, x=x_c, y='Entropy', color=
                        'Ticker', title=title)
                    if forecast_ticker:
                        if forecast_ticker in data.columns:
                            s_cast = data[forecast_ticker].dropna()
                            if not s_cast.empty:
                                try:
                                    from src.forecasting import forecast_generic_timeseries
                                    fcast = forecast_generic_timeseries(s_cast,
                                        horizon=horizon, method='arima')
                                    if not fcast.isnull().all():
                                        x_fcast = [s_cast.index[-1]] + list(fcast
                                            .index)
                                        y_fcast = [s_cast.iloc[-1]] + list(fcast
                                            .values)
                                        fig.add_trace(go.Scatter(x=x_fcast, y=
                                            y_fcast, mode='lines+markers', name
                                            =
                                            f'{forecast_ticker} Forecast ({horizon}d)'
                                            , line=dict(dash='dot', width=2)))
                                except Exception as e:
                                    st.warning(
                                        f'Forecast error for {title}: {e}')
                    st.plotly_chart(fig, use_container_width=True)
                st.subheader('1. Shannon Entropy (Distribution)')
                plot_entropy(ent_shannon,
                    f"Rolling Shannon Entropy ({st.session_state.get('ent_window', window)} days)"
                    , ent_forecast_ticker, ent_horizon)
                st.subheader('2. Permutation Entropy (Complexity)')
                plot_entropy(ent_perm,
                    f"Rolling Permutation Entropy ({st.session_state.get('ent_window', window)} days)"
                    , ent_forecast_ticker, ent_horizon)
    if active_section == 'Bubble Scanner':
        with st.expander('💡 Learn about this feature'):
            st.markdown(
                """
                ### Bubble & Crisis Detection
                This tool uses statistical "distance from trend" to identify when a stock has entered an unsustainable parabolic move (Bubble) or a panic sell-off (Crash).
                
                **Technical Insights:**
                - **Price Deviation**: We calculate the percentage distance of the current price from its 200-day moving average.
                  $$\\text{Dev} = \\frac{P_t - \\text{SMA}_{200}}{\\text{SMA}_{200}}$$
                - **Bubble Risk Score**: A Z-Score based mapping of this deviation.
                  $$Z = \\frac{\\text{Dev} - \\mu_{\\text{Dev}}}{\\sigma_{\\text{Dev}}}$$
                  $$\\text{Risk Score} = \\text{Clip}(50 + 15Z, 0, 100)$$
                
                **Usage Scenario:**
                - *Exit Strategy*: When the **Risk Score** crosses above 80 and the regime turns "Bubble" (Violet), it is statistically a high-probability time to take profits or hedge.
            """
                )
        if df_prices.empty:
            show_run_reminder('Bubble & Crisis Detection')
        else:
            st.header('Bubble & Crisis Detection')
            col_bub_1, col_bub_2 = st.columns([3, 1])
            with col_bub_1:
                focus_ticker = st.selectbox(
                    'Select Ticker for Detailed Breakdown', df_prices.columns, format_func=format_ticker)
            with col_bub_2:
                bub_horizon = st.slider('Risk Forecast Horizon', 5, 30, 5,
                    key='bub_horizon')
            series = df_prices[focus_ticker]
            if '1d' in interval or '1wk' in interval:
                b_thresh = 0.2
                c_thresh = -0.15
                l_window = 200
            else:
                b_thresh = 0.03
                c_thresh = -0.03
                l_window = min(200, len(series) // 2) if len(series
                    ) > 50 else 20
            regimes, deviation = detect_regime(series, long_window=l_window,
                bubble_threshold=b_thresh, crash_threshold=c_thresh)
            risk_score = bubble_risk_score(series, None, window=l_window)
            df_plot = pd.DataFrame({'Price': series, 'Regime': regimes})
            df_reset = df_plot.reset_index()
            x_col = df_reset.columns[0]
            color_map = {k: v['color'] for k, v in REGIME_STYLES.items()}
            fig_bubble = px.scatter(df_reset, x=x_col, y='Price', color=
                'Regime', title=f'Regime Detection for {focus_ticker}',
                color_discrete_map=color_map)
            fig_bubble.add_trace(go.Scatter(x=df_plot.index, y=df_plot[
                'Price'], mode='lines', line=dict(color='gray', width=1),
                showlegend=False))
            st.plotly_chart(fig_bubble, use_container_width=True)
            st.subheader('Current Risk Score')
            current_score = risk_score.iloc[-1]
            st.metric('Bubble Risk Score (0-100)', f'{current_score:.1f}')
            df_risk = risk_score.to_frame(name='Risk Score').reset_index()
            if df_risk.columns[0] not in ['Date', 'Datetime']:
                df_risk.rename(columns={df_risk.columns[0]: 'Date'},
                    inplace=True)
            x_col_risk = df_risk.columns[0]
            if df_risk['Risk Score'].isnull().all():
                st.warning('Not enough data to calculate Bubble Risk Score.')
            else:
                fig_risk = px.line(df_risk, x=x_col_risk, y='Risk Score',
                    title=f'Bubble Risk Score: {focus_ticker}')
                fig_risk.update_layout(yaxis_range=[0, 110])
                fig_risk.add_hrect(y0=80, y1=100, line_width=0, fillcolor=
                    'red', opacity=0.1, annotation_text='High Risk')
                fig_risk.add_hrect(y0=0, y1=20, line_width=0, fillcolor=
                    'green', opacity=0.1, annotation_text='Oversold')
                try:
                    from src.forecasting import forecast_generic_timeseries
                    fcast_risk = forecast_generic_timeseries(risk_score,
                        horizon=bub_horizon, method='arima')
                    fcast_risk = fcast_risk.clip(0, 100)
                    if not fcast_risk.isnull().all():
                        last_date = df_risk[x_col_risk].iloc[-1]
                        last_val = risk_score.iloc[-1]
                        x_fcast = [last_date] + list(fcast_risk.index)
                        y_fcast = [last_val] + list(fcast_risk.values)
                        fig_risk.add_trace(go.Scatter(x=x_fcast, y=y_fcast,
                            mode='lines+markers', name=
                            f'Forecast ({bub_horizon}d)', line=dict(dash=
                            'dot', color='red')))
                except Exception as e:
                    st.warning(f'Risk Forecast Error: {e}')
                st.plotly_chart(fig_risk, use_container_width=True)
    if active_section == 'Risk Profiler':
        with st.expander('💡 Learn about this feature'):
            st.markdown(
                """
                ### Retail Investor Risk Profiler
                This module translates raw volatility and math into a suitability matrix for different investor types.
                
                **Core Metrics:**
                - **Beta ($\\beta$):** Measures sensitivity relative to the Nifty 50. $\\beta > 1$ is aggressive (more volatile than market); $\\beta < 1$ is defensive.
                  $$\\beta = \\frac{\\text{Cov}(r_s, r_m)}{\\text{Var}(r_m)}$$
                - **Max Drawdown (MDD):** The largest peak-to-trough drop. It represents the "worst-case scenario" for an investor.
                  $$\\text{MDD} = \\frac{P_t - \\text{Peak}}{\\text{Peak}}$$
                - **Stability Score:** The $R^2$ of the price's linear trend, indicating how predictable the growth is.
                
                **Usage Scenario:**
                - *Portfolio Health*: Check the **Suitability** column. If a stock is marked as "⚠️ Aggressive for Profile," it means its current volatility or beta is higher than what is recommended for your profile.
            """
                )
        if df_prices.empty:
            show_run_reminder('Retail Investor Risk Profiler')
        else:
            st.header('Retail Investor Risk Profiler')
            st.markdown(
                'Classifies stocks based on Historical Returns, Drawdowns, Beta, Volatility, and Stability.'
                )
            try:
                benchmark_ticker = '^NSEI'
                if benchmark_ticker in df_returns.columns:
                    bench_returns = df_returns[benchmark_ticker]
                    current_regimes = detect_market_regime(df_prices[
                        benchmark_ticker], bubble_threshold=st.
                        session_state.get('b_thresh', 0.2), crash_threshold
                        =st.session_state.get('c_thresh', -0.1))
                    current_regime = current_regimes.iloc[-1]
                else:
                    bench_returns = None
                    current_regime = 'Sideways'
                style = REGIME_STYLES.get(current_regime, REGIME_STYLES[
                    'Sideways'])
                color_map = {'Bull': 'green', 'Bear': 'red', 'Bubble':
                    'violet', 'Crash': 'red', 'Recovery': 'blue',
                    'Correction': 'orange', 'Sideways': 'gray',
                    'Initializing': 'gray'}
                s_color = color_map.get(current_regime, 'gray')
                st.info(
                    f"**Current Market Regime:** :{s_color}[{style['label']}]")
                rec_cols = st.columns(3)
                investor_types = ['Conservative Investor',
                    'Moderate Investor', 'Aggressive Investor']
                for i, itype in enumerate(investor_types):
                    sug_risk = get_suggested_risk(current_regime, itype)
                    rec_cols[i].metric(itype, f'Suggested: {sug_risk} Risk')
                st.divider()
                risk_data = []
                for ticker in df_returns.columns:
                    if (ticker == benchmark_ticker and benchmark_ticker not in
                        selected_tickers):
                        continue
                    p_series = df_prices[ticker].dropna()
                    r_series = df_returns[ticker].dropna()
                    if len(p_series) < 20:
                        continue
                    metrics = calculate_risk_metrics(p_series, r_series,
                        benchmark_returns=bench_returns, annualize_factor=
                        annualize_factor)
                    category = classify_stock_risk(metrics)
                    profile = get_investor_match(category)
                    risk_data.append({'Ticker': ticker, 'Risk Category':
                        category, 'Investor Profile': profile,
                        'Ann. Return':
                        f"{metrics['Annualized Return']:.1%}", 'Volatility':
                        f"{metrics['Volatility']:.1%}", 'Max Drawdown':
                        f"{metrics['Max Drawdown']:.1%}", 'Beta':
                        f"{metrics['Beta']:.2f}", 'Stability':
                        f"{metrics['Stability Score']:.2f}"})
                if risk_data:
                    df_risk_table = pd.DataFrame(risk_data)
                    profile_list = ['Conservative Investor',
                        'Moderate Investor', 'Aggressive Investor']
                    profile_filter = st.multiselect(
                        'Filter by Investor Profile', profile_list, default
                        =profile_list)
                    df_filtered = df_risk_table[df_risk_table[
                        'Investor Profile'].isin(profile_filter)]
                    if not df_filtered.empty:
                        df_filtered = df_filtered.copy()

                        def color_risk(val):
                            if val == 'High':
                                return (
                                    'background-color: rgba(231, 76, 60, 0.4)')
                            if val == 'Moderate':
                                return (
                                    'background-color: rgba(241, 196, 15, 0.4)'
                                    )
                            if val == 'Low':
                                return (
                                    'background-color: rgba(46, 204, 113, 0.4)'
                                    )
                            return ''
                        if len(profile_filter) == 1:
                            target_profile = profile_filter[0]
                            recommended_risk = get_suggested_risk(
                                current_regime, target_profile)

                            def check_suitability(row):
                                actual = row['Risk Category']
                                risk_levels = {'Low': 1, 'Moderate': 2,
                                    'High': 3}
                                act_lvl = risk_levels.get(actual, 2)
                                rec_lvl = risk_levels.get(recommended_risk, 2)
                                if act_lvl <= rec_lvl:
                                    return '✅ Suitable'
                                else:
                                    return '⚠️ Aggressive for Profile'
                            df_filtered['Suitability'] = df_filtered.apply(
                                check_suitability, axis=1)
                        st.dataframe(df_filtered.style.map(color_risk,
                            subset=['Risk Category']), use_container_width=True
                            )
                        st.subheader('Risk vs. Return Analysis')
                        scatter_data = []
                        for d in risk_data:
                            try:
                                scatter_data.append({'Ticker': d['Ticker'],
                                    'Risk (Volatility)': float(d[
                                    'Volatility'].strip('%').replace(',',
                                    '')) / 100, 'Return (Annualized)': 
                                    float(d['Ann. Return'].strip('%').
                                    replace(',', '')) / 100, 'Category': d[
                                    'Risk Category']})
                            except Exception:
                                continue
                        if scatter_data:
                            df_scatter = pd.DataFrame(scatter_data)
                            fig_scatter = px.scatter(df_scatter, x=
                                'Risk (Volatility)', y=
                                'Return (Annualized)', color='Category',
                                text='Ticker', size_max=60, title=
                                'Risk-Return Profile', color_discrete_map={
                                'Low': '#2ecc71', 'Moderate': '#f1c40f',
                                'High': '#e74c3c'})
                            fig_scatter.update_traces(textposition='top center'
                                )
                            st.plotly_chart(fig_scatter,
                                use_container_width=True)
                    else:
                        st.warning('No tickers match the selected filters.')
                else:
                    st.info(
                        'Select more tickers or a longer period to see risk profiling.'
                        )
            except Exception as e:
                st.error(f'Risk Profiler Error: {e}')
    if active_section == 'Regime Analysis':
        with st.expander('💡 Learn about this feature'):
            st.markdown(
                """
                ### Market Regime Analysis
                Regimes are persistent market states (Bull/Bear) that dictate the "probability of success" for different strategies.
                
                **Technical Insights:**
                - **Trend Logic**: We use a combination of 50-day and 200-day Simple Moving Averages (SMA) plus momentum checks.
                - **Market Breadth**: The percentage of stocks in your selection trading above their 200-day SMA.
                  $$\\text{Breadth} = \\frac{\\text{Count}(P_i > \\text{SMA}_{200,i})}{N} \\times 100$$
                
                **Usage Scenario:**
                - *Market Timing*: Only look for new "Long" entries when the background is **Green (Bull)**. During **Red (Bear)** or **Orange (Correction)** phases, prioritize capital preservation.
            """
                )
        if df_prices.empty:
            show_run_reminder('Market Regime Detection')
        else:
            try:
                st.header('Stock Market Regime Detection')
                st.markdown(
                    'Identifies Bull, Bear, and Sideways market phases using Moving Averages and Momentum.'
                    )
                regime_ticker = st.selectbox('Select Ticker for Regime View',
                    df_prices.columns, key='regime_sel')
                if regime_ticker:
                    p_series = df_prices[regime_ticker].dropna()
                    if len(p_series) > 10:
                        regimes = detect_market_regime(p_series,
                            bubble_threshold=st.session_state.get(
                            'b_thresh', 0.2), crash_threshold=st.
                            session_state.get('c_thresh', -0.1))
                        df_regime = pd.DataFrame({'Price': p_series,
                            'Regime': regimes}).reset_index()
                        exclude_cols = ['Price', 'Regime']
                        x_col_list = [c for c in df_regime.columns if c not in
                            exclude_cols]
                        x_col = x_col_list[0
                            ] if x_col_list else df_regime.columns[0]
                        fig_regime = px.line(df_regime, x=x_col, y='Price',
                            title=f'Market Regimes: {regime_ticker}')
                        df_regime['regime_group'] = (df_regime['Regime'] !=
                            df_regime['Regime'].shift()).cumsum()
                        regime_groups = df_regime.groupby('regime_group').agg({
                            'Regime': 'first', x_col: ['first', 'last']})
                        regime_groups.columns = ['Regime', 'Start', 'End']
                        if len(regime_groups) > 1:
                            regime_groups['End'] = regime_groups['Start'
                                ].shift(-1)
                        if len(df_regime) > 0:
                            last_ts = df_regime[x_col].iloc[-1]
                            tz = last_ts.tz if hasattr(last_ts, 'tz') else None
                            try:
                                if '1d' in interval:
                                    last_ts += pd.Timedelta(days=1)
                                else:
                                    last_ts += pd.Timedelta(minutes=5)
                            except Exception:
                                pass
                            regime_groups['End'] = regime_groups['End'].astype(
                                object)
                            regime_groups.at[regime_groups.index[-1], 'End'
                                ] = last_ts
                        for _, group in regime_groups.iterrows():
                            regime = group['Regime']
                            style = REGIME_STYLES.get(regime, REGIME_STYLES
                                .get('Sideways'))
                            if pd.notnull(group['Start']) and pd.notnull(group
                                ['End']):
                                fig_regime.add_vrect(x0=group['Start'], x1=
                                    group['End'], fillcolor=style['color'],
                                    opacity=0.8, layer='below', line_width=
                                    0, annotation_text=style['label'] if 
                                    regime != 'Initializing' else '',
                                    annotation_position='top left',
                                    annotation_font_size=10,
                                    annotation_font_color='gray')
                        fig_regime.update_traces(line=dict(width=2, color=
                            'white'))
                        fig_regime.update_layout(template='plotly_dark',
                            yaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                            xaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
                        st.plotly_chart(fig_regime, use_container_width=True)
                        if len(df_prices.columns) > 1:
                            st.subheader('Market Breadth (Aggregate)')
                            breadth = calculate_market_breadth(df_prices)
                            if not breadth.empty:
                                fig_breadth = px.line(breadth, title=
                                    '% of Stocks Above 200-day SMA')
                                fig_breadth.add_hline(y=70, line_dash=
                                    'dash', line_color='red',
                                    annotation_text='Overbought')
                                fig_breadth.add_hline(y=30, line_dash=
                                    'dash', line_color='green',
                                    annotation_text='Oversold')
                                st.plotly_chart(fig_breadth,
                                    use_container_width=True)
                    else:
                        st.warning(
                            'Insufficient data for Regime Detection (needs at least 20 points).'
                            )
            except Exception as e:
                st.error(f'Regime Analysis Error: {e}')


if st.session_state['page'] == 'home':
    st.markdown(
        """
        <div class="hero-container">
            <h1 class="hero-title">Financial Market Risk Assessment</h1>
            <p class="hero-subtitle">Advanced volatility, entropy, and regime analysis for modern retail investors.</p>
        </div>
    """
        , unsafe_allow_html=True)
    col_c1, col_c2, col_c3 = st.columns([1, 2, 1])
    with col_c2:
        if st.button('Start Analysis Dashboard', type='primary',
            use_container_width=True):
            navigate_to('dashboard')
    st.markdown(
        """
        <div class="feature-grid">
            <div class="feature-card">
                <h4>Live Monitor</h4>
                <p>Real-time market status and intraday volatility spikes tracking.</p>
            </div>
            <div class="feature-card">
                <h4>Advanced Entropy</h4>
                <p>Decoding market complexity through Shannon and Structural entropy layers.</p>
            </div>
            <div class="feature-card">
                <h4>Regime Detection</h4>
                <p>Identifying Bull, Bear, and Sideways phases with precision modeling.</p>
            </div>
        </div>
    """
        , unsafe_allow_html=True)
elif st.session_state['page'] == 'dashboard':
    show_dashboard()
