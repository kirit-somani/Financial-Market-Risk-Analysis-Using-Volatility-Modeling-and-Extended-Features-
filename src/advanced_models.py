import pandas as pd
import numpy as np
from arch import arch_model
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import warnings
warnings.filterwarnings('ignore')


def calculate_gjr_garch_volatility(returns_series, annualize_factor=np.sqrt
    (252)):
    clean_returns = returns_series.dropna()
    if len(clean_returns) < 50:
        return pd.Series(np.nan, index=returns_series.index)
    if clean_returns.std() == 0:
        return pd.Series(0.0, index=returns_series.index)
    scaled_returns = clean_returns * 100
    try:
        model = arch_model(scaled_returns, vol='Garch', p=1, o=1, q=1, dist='t'
            )
        res = model.fit(disp='off', show_warning=False)
        conditional_vol = res.conditional_volatility / 100
        ann_vol = conditional_vol * annualize_factor
        return ann_vol.reindex(returns_series.index)
    except Exception:
        return pd.Series(np.nan, index=returns_series.index)


def calculate_hybrid_garch_svr(returns_series, annualize_factor=np.sqrt(252)):
    from src.metrics import calculate_garch_volatility
    garch_ann_vol = calculate_garch_volatility(returns_series,
        annualize_factor=annualize_factor)
    if garch_ann_vol.isnull().all():
        return garch_ann_vol
    garch_daily_vol = garch_ann_vol / annualize_factor
    clean_rets = returns_series.dropna()
    common_idx = clean_rets.index.intersection(garch_daily_vol.index)
    if len(common_idx) < 50:
        return garch_ann_vol
    y_true_proxy = clean_rets.loc[common_idx].abs()
    y_garch_pred = garch_daily_vol.loc[common_idx]
    residuals = y_true_proxy - y_garch_pred
    df_feat = pd.DataFrame({'resid': residuals, 'garch_vol': y_garch_pred})
    lags = 3
    for lag in range(1, lags + 1):
        df_feat[f'lag_resid_{lag}'] = df_feat['resid'].shift(lag)
    df_feat = df_feat.dropna()
    if df_feat.empty:
        return garch_ann_vol
    X = df_feat[[f'lag_resid_{lag}' for lag in range(1, lags + 1)] + [
        'garch_vol']].values
    y = df_feat['resid'].values
    regr = make_pipeline(StandardScaler(), SVR(kernel='rbf', C=1.0, epsilon
        =0.001))
    regr.fit(X, y)
    pred_residuals = regr.predict(X)
    corrected_daily_vol = y_garch_pred.loc[df_feat.index] + pred_residuals
    corrected_daily_vol = corrected_daily_vol.clip(lower=0.001)
    hybrid_vol = corrected_daily_vol * annualize_factor
    final_series = pd.Series(np.nan, index=returns_series.index)
    final_series.loc[hybrid_vol.index] = hybrid_vol
    final_series = final_series.fillna(garch_ann_vol)
    return final_series


def calculate_hybrid_garch_rf(returns_series, annualize_factor=np.sqrt(252)):
    from src.metrics import calculate_garch_volatility
    garch_ann_vol = calculate_garch_volatility(returns_series,
        annualize_factor=annualize_factor)
    if garch_ann_vol.isnull().all():
        return garch_ann_vol
    garch_daily = garch_ann_vol / annualize_factor
    clean_rets = returns_series.dropna()
    common_idx = clean_rets.index.intersection(garch_daily.index)
    if len(common_idx) < 50:
        return garch_ann_vol
    y_true = clean_rets.loc[common_idx].abs()
    y_pred_base = garch_daily.loc[common_idx]
    residuals = y_true - y_pred_base
    df_feat = pd.DataFrame({'resid': residuals, 'garch': y_pred_base})
    lags = 3
    for lag in range(1, lags + 1):
        df_feat[f'lag_resid_{lag}'] = df_feat['resid'].shift(lag)
    df_feat = df_feat.dropna()
    if df_feat.empty:
        return garch_ann_vol
    X = df_feat.drop(columns=['resid']).values
    y = df_feat['resid'].values
    rf = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
    rf.fit(X, y)
    pred_resid = rf.predict(X)
    final_vol_daily = y_pred_base.loc[df_feat.index] + pred_resid
    final_vol_daily = final_vol_daily.clip(lower=0.001)
    final_series = pd.Series(np.nan, index=returns_series.index)
    final_series.loc[final_vol_daily.index
        ] = final_vol_daily * annualize_factor
    return final_series.fillna(garch_ann_vol)


def get_best_volatility_model(returns_series, annualize_factor=np.sqrt(252)):
    from src.metrics import calculate_ewma_volatility, calculate_garch_volatility
    models = {}
    try:
        models['GARCH-SVR (Hybrid)'] = calculate_hybrid_garch_svr(
            returns_series, annualize_factor=annualize_factor)
        models['GARCH-RF (Hybrid)'] = calculate_hybrid_garch_rf(returns_series,
            annualize_factor=annualize_factor)
        models['GJR-GARCH (Asymmetric)'] = calculate_gjr_garch_volatility(
            returns_series, annualize_factor=annualize_factor)
        models['GARCH (Standard)'] = calculate_garch_volatility(returns_series,
            annualize_factor=annualize_factor)
        clean_ret = returns_series.dropna()
        true_daily_variance = clean_ret ** 2
        best_mse = float('inf')
        best_name = None
        best_series = None
        debug_info = []
        for name, vol_series in models.items():
            if vol_series is None or vol_series.isnull().all():
                continue
            daily_var_est = (vol_series / annualize_factor) ** 2
            common_idx = daily_var_est.index.intersection(true_daily_variance
                .index)
            if len(common_idx) < 10:
                continue
            y_true = true_daily_variance.loc[common_idx]
            y_pred = daily_var_est.loc[common_idx]
            mse = np.mean((y_true - y_pred) ** 2)
            debug_info.append(f'{name}: MSE={mse:.2e}')
            if mse < best_mse:
                best_mse = mse
                best_name = name
                best_series = vol_series
        if best_name is None:
            v = calculate_ewma_volatility(returns_series, annualize_factor=
                annualize_factor)
            return ('EWMA', v,
                'Comparison failed or no valid models found, defaulting to EWMA.'
                )
        summary = (
            f'Best Model: **{best_name}**\n\nMetric: Mean Squared Error (Lower is better)\n'
             + '\n'.join([f'- {s}' for s in debug_info]))
        return best_name, best_series, summary
    except Exception as e:
        print(f'Auto-select failed: {e}')
        v = calculate_ewma_volatility(returns_series, annualize_factor=
            annualize_factor)
        return 'EWMA', v, f'Auto-select error: {str(e)}'
