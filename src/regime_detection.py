import pandas as pd
REGIME_STYLES = {'Bull': {'color': 'rgba(46, 204, 113, 0.25)', 'label':
    'Bull (Uptrend)'}, 'Bear': {'color': 'rgba(231, 76, 60, 0.3)', 'label':
    'Bear (Downtrend)'}, 'Bubble': {'color': 'rgba(155, 89, 182, 0.35)',
    'label': 'Bubble (Overextended)'}, 'Crash': {'color':
    'rgba(0, 0, 0, 0.5)', 'label': 'Crash (Sharp Drop)'}, 'Recovery': {
    'color': 'rgba(52, 152, 219, 0.25)', 'label': 'Recovery (Bull Rebound)'
    }, 'Correction': {'color': 'rgba(241, 196, 15, 0.3)', 'label':
    'Correction (Temporary Dip)'}, 'Sideways': {'color':
    'rgba(127, 140, 141, 0.3)', 'label': 'Sideways (Consolidation)'},
    'Initializing': {'color': 'rgba(255, 255, 255, 0.1)', 'label':
    'Initializing'}}


def detect_market_regime(prices, short_window=50, long_window=200,
    bubble_threshold=0.2, crash_threshold=-0.1):
    if len(prices) < 20:
        return pd.Series('Initializing', index=prices.index)
    actual_long = min(long_window, len(prices) // 2)
    actual_short = min(short_window, actual_long // 2)
    actual_long = max(actual_long, 10)
    actual_short = max(actual_short, 5)
    sma_short = prices.rolling(window=actual_short, min_periods=1).mean()
    sma_long = prices.rolling(window=actual_long, min_periods=1).mean()
    p_adj = min(5, len(prices) // 5) if len(prices) > 5 else 1
    short_rets = prices.pct_change(periods=p_adj)
    regimes = pd.Series('Sideways', index=prices.index)
    above_long = prices > sma_long
    below_long = prices < sma_long
    sma_cross_up = sma_short > sma_long
    sma_cross_down = sma_short < sma_long
    bull_mask = above_long & sma_cross_up
    regimes[bull_mask] = 'Bull'
    bear_mask = below_long & sma_cross_down
    regimes[bear_mask] = 'Bear'
    recovery_mask = (prices > sma_short) & sma_cross_down
    regimes[recovery_mask] = 'Recovery'
    correction_mask = (prices < sma_short) & sma_cross_up
    regimes[correction_mask] = 'Correction'
    deviation = (prices - sma_long) / sma_long
    bubble_mask = deviation > bubble_threshold
    regimes[bubble_mask] = 'Bubble'
    crash_mask = short_rets < crash_threshold
    regimes[crash_mask] = 'Crash'
    regimes[sma_long.isna()] = 'Initializing'
    return regimes


def calculate_market_breadth(df_prices):
    if df_prices.empty:
        return pd.Series()
    actual_window = min(200, len(df_prices) // 2)
    actual_window = max(actual_window, 10)
    sma_long = df_prices.rolling(window=actual_window, min_periods=1).mean()
    above_sma = (df_prices > sma_long).astype(int)
    breadth = above_sma.sum(axis=1) / df_prices.shape[1] * 100
    return breadth
