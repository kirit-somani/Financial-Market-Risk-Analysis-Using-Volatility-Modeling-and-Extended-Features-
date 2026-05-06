import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from src.data_loader import fetch_data
from src.bubble import detect_regime


def generate_ground_truth(prices, forward_window=60, crash_threshold=-0.2):
    indexer = pd.api.indexers.FixedForwardWindowIndexer(window_size=
        forward_window)
    future_low = prices.rolling(window=indexer, min_periods=1).min()
    future_return = (future_low - prices) / prices
    ground_truth = (future_return < crash_threshold).astype(int)
    return ground_truth


def evaluate_bubble_model(prices, regimes):
    y_true = generate_ground_truth(prices)
    y_pred = (regimes == 'Bubble').astype(int)
    valid_idx = y_true.dropna().index.intersection(y_pred.dropna().index)
    if len(valid_idx) > 60:
        valid_idx = valid_idx[:-60]
    else:
        return {'Accuracy': np.nan, 'Precision': np.nan, 'Recall': np.nan,
            'F1 Score': np.nan, 'Confusion Matrix': [[0, 0], [0, 0]]}
    y_true = y_true.loc[valid_idx]
    y_pred = y_pred.loc[valid_idx]
    if len(y_true) == 0:
        return {'Accuracy': np.nan, 'Precision': np.nan, 'Recall': np.nan,
            'F1 Score': np.nan, 'Confusion Matrix': [[0, 0], [0, 0]]}
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1 Score':
        f1, 'Confusion Matrix': cm}


def run_bulk_validation(tickers, progress_callback=None):
    results = []
    for i, ticker in enumerate(tickers):
        if progress_callback:
            progress_callback(i / len(tickers), f'Processing {ticker}...')
        try:
            df = fetch_data([ticker], period='max')
            if df.empty:
                continue
            prices = df[ticker]
            if len(prices) < 260:
                continue
            regimes, _ = detect_regime(prices)
            metrics = evaluate_bubble_model(prices, regimes)
            metrics['Ticker'] = ticker
            results.append(metrics)
        except Exception as e:
            print(f'Error {ticker}: {e}')
            results.append({'Ticker': ticker, 'Accuracy': np.nan,
                'Precision': np.nan, 'Recall': np.nan, 'F1 Score': np.nan,
                'Error': str(e)})
    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results)
