import pandas as pd
from src.regime_detection import detect_market_regime


def detect_regime(price_series, short_window=50, long_window=200,
    bubble_threshold=0.2, crash_threshold=-0.1):
    regimes = detect_market_regime(price_series, short_window, long_window,
        bubble_threshold, crash_threshold)
    sma_long = price_series.rolling(window=long_window).mean()
    deviation = (price_series - sma_long) / sma_long
    return regimes, deviation


def bubble_risk_score(price_series, vol_series, window=200):
    n = price_series.count()
    if n < 50:
        return pd.Series(50, index=price_series.index)
    eff_window = min(window, n // 2) if n > 100 else 20
    ma = price_series.rolling(eff_window, min_periods=1).mean()
    dist = (price_series - ma) / ma
    if n < window * 2:
        roll_mean = dist.expanding().mean()
        roll_std = dist.expanding().std()
    else:
        roll_mean = dist.rolling(window=eff_window).mean()
        roll_std = dist.rolling(window=eff_window).std()
    roll_std = roll_std.replace(0, 1)
    z_score = (dist - roll_mean) / roll_std
    score = 50 + z_score * 15
    score = score.clip(0, 100)
    return score
