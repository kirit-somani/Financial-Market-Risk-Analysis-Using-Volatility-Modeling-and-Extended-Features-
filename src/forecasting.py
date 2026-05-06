import pandas as pd
import numpy as np
from arch import arch_model
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings('ignore')


def forecast_volatility(returns_series, model_name, horizon=5,
    annualize_factor=np.sqrt(252)):
    if 'GARCH-SVR' in model_name:
        return forecast_hybrid_volatility(returns_series, 'svr', horizon,
            annualize_factor)
    elif 'GARCH-RF' in model_name:
        return forecast_hybrid_volatility(returns_series, 'rf', horizon,
            annualize_factor)
    else:
        return forecast_garch_volatility(returns_series, horizon,
            annualize_factor)


def forecast_garch_volatility(returns_series, horizon=5, annualize_factor=
    np.sqrt(252)):
    clean_returns = returns_series.dropna()
    if len(clean_returns) < 50:
        return pd.Series([np.nan] * horizon)
    scaled_returns = clean_returns * 100
    try:
        model = arch_model(scaled_returns, vol='Garch', p=1, q=1, dist='Normal'
            )
        res = model.fit(disp='off', show_warning=False)
        forecasts = res.forecast(horizon=horizon)
        var_forecast = forecasts.variance.iloc[-1]
        vol_forecast_ann = np.sqrt(var_forecast) / 100 * annualize_factor
        last_date = returns_series.index[-1]
        future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1
            ), periods=horizon)
        return pd.Series(vol_forecast_ann.values, index=future_dates)
    except Exception as e:
        print(f'GARCH Forecast failed: {e}')
        return pd.Series([np.nan] * horizon)


def forecast_hybrid_volatility(returns_series, ml_type='svr', horizon=5,
    annualize_factor=np.sqrt(252)):
    garch_fcast = forecast_garch_volatility(returns_series, horizon,
        annualize_factor)
    from src.advanced_models import calculate_hybrid_garch_svr, calculate_hybrid_garch_rf
    if ml_type == 'svr':
        hist_vol = calculate_hybrid_garch_svr(returns_series, annualize_factor)
    else:
        hist_vol = calculate_hybrid_garch_rf(returns_series, annualize_factor)
    from src.metrics import calculate_garch_volatility
    base_garch_hist = calculate_garch_volatility(returns_series,
        annualize_factor)
    last_idx = returns_series.index[-1]
    if last_idx in hist_vol.index and last_idx in base_garch_hist.index:
        bias = hist_vol.loc[last_idx] - base_garch_hist.loc[last_idx]
    else:
        bias = 0
    decay = np.linspace(1.0, 0.2, horizon)
    adjusted_fcast = garch_fcast + bias * decay
    return adjusted_fcast.clip(lower=0.001)


def forecast_generic_timeseries(series, horizon=5, method='arima'):
    clean_series = series.dropna()
    if len(clean_series) < 30:
        return pd.Series([np.nan] * horizon)
    try:
        if method == 'arima':
            model = ARIMA(clean_series, order=(1, 1, 0))
            model_fit = model.fit()
            forecast = model_fit.forecast(steps=horizon)
        elif method == 'ses':
            model = ExponentialSmoothing(clean_series, trend=None, seasonal
                =None)
            model_fit = model.fit()
            forecast = model_fit.forecast(steps=horizon)
        else:
            return pd.Series([np.nan] * horizon)
        last_date = series.index[-1]
        future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1
            ), periods=horizon)
        return pd.Series(forecast.values, index=future_dates)
    except Exception as e:
        print(f'TimeSeries Forecast failed: {e}')
        return pd.Series([np.nan] * horizon)
