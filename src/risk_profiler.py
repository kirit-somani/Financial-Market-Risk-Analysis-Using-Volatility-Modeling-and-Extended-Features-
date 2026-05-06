import numpy as np


def calculate_risk_metrics(prices, returns, benchmark_returns=None,
    annualize_factor=np.sqrt(252)):
    metrics = {}
    total_return = prices.iloc[-1] / prices.iloc[0
        ] - 1 if not prices.empty else 0
    bars_per_year = annualize_factor ** 2
    years = len(prices) / bars_per_year
    if years > 0 and total_return > -1:
        metrics['Annualized Return'] = (1 + total_return) ** (1 / years) - 1
    else:
        metrics['Annualized Return'] = 0
    roll_max = prices.cummax()
    drawdown = (prices - roll_max) / roll_max
    metrics['Max Drawdown'] = drawdown.min()
    metrics['Volatility'] = returns.std() * annualize_factor
    if benchmark_returns is not None:
        common_idx = returns.index.intersection(benchmark_returns.index)
        if len(common_idx) > 10:
            s_ret = returns.loc[common_idx]
            b_ret = benchmark_returns.loc[common_idx]
            valid_mask = ~s_ret.isna() & ~b_ret.isna()
            s_ret = s_ret[valid_mask]
            b_ret = b_ret[valid_mask]
            if len(s_ret) > 5:
                variance = np.var(b_ret)
                if variance > 1e-12:
                    covariance = np.cov(s_ret, b_ret)[0, 1]
                    metrics['Beta'] = covariance / variance
                else:
                    metrics['Beta'] = 1.0
            else:
                metrics['Beta'] = 1.0
        else:
            metrics['Beta'] = 1.0
    else:
        metrics['Beta'] = 1.0
    x = np.arange(len(prices))
    y = prices.values
    if len(y) > 10:
        std_y = np.std(y)
        if std_y > 1e-09:
            slope, intercept = np.polyfit(x, y, 1)
            y_pred = slope * x + intercept
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            metrics['Stability Score'
                ] = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        else:
            metrics['Stability Score'] = 1.0
    else:
        metrics['Stability Score'] = 0
    return metrics


def classify_stock_risk(metrics):
    score = 0
    vol = metrics['Volatility']
    if vol > 0.35:
        score += 3
    elif vol > 0.2:
        score += 2
    else:
        score += 1
    dd = metrics['Max Drawdown']
    if dd < -0.4:
        score += 3
    elif dd < -0.2:
        score += 2
    else:
        score += 1
    beta = metrics['Beta']
    if beta > 1.3:
        score += 3
    elif beta > 0.8:
        score += 2
    else:
        score += 1
    avg_score = score / 3
    if avg_score >= 2.5:
        category = 'High'
    elif avg_score >= 1.5:
        category = 'Moderate'
    else:
        category = 'Low'
    return category


def get_investor_match(category):
    mapping = {'Low': 'Conservative Investor', 'Moderate':
        'Moderate Investor', 'High': 'Aggressive Investor'}
    return mapping.get(category, 'Moderate Investor')


def get_suggested_risk(market_regime, investor_profile):
    matrix = {'Bull': {'Conservative Investor': 'Moderate',
        'Moderate Investor': 'High', 'Aggressive Investor': 'High'}, 'Bear':
        {'Conservative Investor': 'Low', 'Moderate Investor': 'Low',
        'Aggressive Investor': 'Moderate'}, 'Sideways': {
        'Conservative Investor': 'Low', 'Moderate Investor': 'Moderate',
        'Aggressive Investor': 'Moderate'}, 'Bubble': {
        'Conservative Investor': 'Moderate', 'Moderate Investor':
        'Moderate', 'Aggressive Investor': 'High'}, 'Crash': {
        'Conservative Investor': 'Low', 'Moderate Investor': 'Moderate',
        'Aggressive Investor': 'High'}, 'Recovery': {
        'Conservative Investor': 'Moderate', 'Moderate Investor': 'High',
        'Aggressive Investor': 'High'}, 'Correction': {
        'Conservative Investor': 'Low', 'Moderate Investor': 'Moderate',
        'Aggressive Investor': 'High'}}
    regime = market_regime if market_regime in matrix else 'Sideways'
    profile = investor_profile
    if 'Conservative' in profile:
        profile = 'Conservative Investor'
    elif 'Moderate' in profile:
        profile = 'Moderate Investor'
    elif 'Aggressive' in profile:
        profile = 'Aggressive Investor'
    else:
        profile = 'Moderate Investor'
    return matrix.get(regime, {}).get(profile, 'Moderate')
