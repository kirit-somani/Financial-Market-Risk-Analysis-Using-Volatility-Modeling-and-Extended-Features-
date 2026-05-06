import math
import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import entropy
import warnings
import networkx as nx
import community as community_louvain
from ripser import ripser
warnings.filterwarnings('ignore')


def calculate_log_returns(df):
    return np.log(df.replace(0, np.nan) / df.shift(1).replace(0, np.nan))


def calculate_ewma_volatility(returns, span=21, annualize_factor=np.sqrt(252)):
    return returns.ewm(span=span, min_periods=5).std() * annualize_factor


def calculate_garch_volatility(returns_series, annualize_factor=np.sqrt(252)):
    clean_returns = returns_series.dropna()
    if len(clean_returns) < 50:
        return pd.Series(np.nan, index=returns_series.index)
    if clean_returns.std() == 0:
        return pd.Series(0.0, index=returns_series.index)
    scaled_returns = clean_returns * 100
    try:
        model = arch_model(scaled_returns, vol='Garch', p=1, q=1, dist='Normal'
            )
        res = model.fit(disp='off', show_warning=False)
        if res.mle_ret_code is not None and res.mle_ret_code > 0:
            return pd.Series(np.nan, index=returns_series.index)
        conditional_vol = res.conditional_volatility / 100
        ann_vol = conditional_vol * annualize_factor
        return ann_vol.reindex(returns_series.index)
    except Exception:
        return pd.Series(np.nan, index=returns_series.index)


def filter_correlation_matrix_rmt(returns_df):
    C = returns_df.corr().fillna(0)
    if C.empty or C.shape[0] < 2:
        return C
    T, N = returns_df.shape
    if T < 2 or N < 2:
        return C
    Q = T / N
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(C)
    except np.linalg.LinAlgError:
        return C
    sigma2 = 1 - np.max(eigenvalues) / N if N > 0 else 1.0
    sigma2 = max(sigma2, 0.01)
    lambda_plus = sigma2 * (1 + 1 / Q + 2 * np.sqrt(1 / Q)) if Q > 0 else 0
    is_noise = eigenvalues <= lambda_plus
    avg_noise_eig = np.mean(eigenvalues[is_noise]) if any(is_noise) else 0
    eigenvalues_filtered = eigenvalues.copy()
    eigenvalues_filtered[is_noise] = avg_noise_eig
    C_filtered = eigenvectors @ np.diag(eigenvalues_filtered) @ eigenvectors.T
    d = np.sqrt(np.maximum(np.diag(C_filtered), 1e-09))
    C_filtered = C_filtered / np.outer(d, d)
    return pd.DataFrame(C_filtered, index=C.index, columns=C.columns)


def calculate_structural_entropy(filtered_corr, top_k=0.5):
    adj_dense = np.abs(filtered_corr.values)
    np.fill_diagonal(adj_dense, 0)
    degrees = np.sum(adj_dense, axis=1)
    total_degree = np.sum(degrees)
    if total_degree == 0:
        return 0
    probs = degrees / total_degree
    probs = probs[probs > 0]
    ent_val = -np.sum(probs * np.log(probs))
    n_nodes = len(degrees)
    return ent_val / np.log(n_nodes) if n_nodes > 1 else 0


def calculate_spectral_entropy(filtered_corr):
    try:
        eigenvalues = np.linalg.eigvalsh(filtered_corr)
        eigenvalues = eigenvalues[eigenvalues > 1e-10]
    except np.linalg.LinAlgError:
        try:
            eigenvalues, _ = np.linalg.eigh(filtered_corr)
            eigenvalues = eigenvalues[eigenvalues > 1e-10]
        except Exception:
            return 0.0
    if len(eigenvalues) == 0:
        return 0.0
    eigenvalues = np.maximum(eigenvalues, 1e-10)
    total_eig = np.sum(eigenvalues)
    if total_eig == 0:
        return 0.0
    probs = eigenvalues / total_eig
    ent_val = -np.sum(probs * np.log(probs))
    n_nodes = len(eigenvalues)
    return ent_val / np.log(n_nodes) if n_nodes > 1 else 0.0


def calculate_persistent_entropy(filtered_corr):
    dist_matrix = np.sqrt(np.maximum(2 * (1 - filtered_corr.values), 0))
    try:
        dgms = ripser(dist_matrix, distance_matrix=True, maxdim=0)['dgms']
        h0 = dgms[0]
        lifetimes = h0[np.isfinite(h0).all(axis=1), 1] - h0[np.isfinite(h0)
            .all(axis=1), 0]
        total_persistence = np.sum(lifetimes)
        n_points = dist_matrix.shape[0]
        return total_persistence / max(1, n_points - 1)
    except Exception:
        return 0


def calculate_shannon_entropy(series, bins=50):
    if len(series) == 0:
        return 0
    counts, _ = np.histogram(series, bins=bins, density=True)
    counts = counts[counts > 0]
    ent_val = entropy(counts)
    return ent_val / np.log(bins) if bins > 1 else ent_val


def calculate_permutation_entropy(time_series, order=3, delay=1):
    x = np.array(time_series)
    n = len(x)
    if n < order * delay:
        return 0
    sorted_idx = []
    for i in range(n - (order - 1) * delay):
        pattern = [x[i + j * delay] for j in range(order)]
        sorted_idx.append(tuple(np.argsort(pattern)))
    counts = pd.Series(sorted_idx).value_counts()
    probs = counts / counts.sum()
    pe = -np.sum(probs * np.log(probs))
    pe /= np.log(math.factorial(order))
    return pe


def rolling_entropy(series, window=60, method='shannon'):
    if len(series) < window:
        return pd.Series(np.nan, index=series.index)
    results = [np.nan] * (window - 1)
    values = series.values
    for i in range(window, len(series) + 1):
        window_data = values[i - window:i]
        window_data = window_data[~np.isnan(window_data)]
        if len(window_data) < 2:
            val = np.nan
        elif method == 'shannon':
            val = calculate_shannon_entropy(window_data)
        elif method == 'permutation':
            val = calculate_permutation_entropy(window_data)
        else:
            val = np.nan
        results.append(val)
    if len(results) != len(series):
        if len(results) < len(series):
            results.extend([np.nan] * (len(series) - len(results)))
        else:
            results = results[:len(series)]
    return pd.Series(results, index=series.index)


def rolling_advanced_entropy(df_returns, window=60, method='structural',
    rmt_filter=True, step=1, progress_callback=None):
    if len(df_returns) < window:
        return pd.Series(np.nan, index=df_returns.index)
    results_indices = []
    values = []
    loop_start_indices = list(range(window, len(df_returns) + 1, step))
    total_steps = len(loop_start_indices)
    for count, i in enumerate(loop_start_indices):
        window_data = df_returns.iloc[i - window:i]
        if rmt_filter:
            corr = filter_correlation_matrix_rmt(window_data)
        else:
            corr = window_data.corr().fillna(0)
        if method == 'structural':
            val = calculate_structural_entropy(corr)
        elif method == 'spectral':
            val = calculate_spectral_entropy(corr)
        elif method == 'persistent':
            val = calculate_persistent_entropy(corr)
        else:
            val = np.nan
        values.append(val)
        results_indices.append(df_returns.index[i - 1])
        if progress_callback:
            progress_callback((count + 1) / total_steps)
    res_series = pd.Series(values, index=results_indices)
    return res_series.reindex(df_returns.index).ffill()
