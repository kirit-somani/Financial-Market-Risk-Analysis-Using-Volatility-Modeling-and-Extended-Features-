import sqlite3
import yfinance as yf
import importlib
import os
from datetime import datetime
from src.database import DB_FILE


def check_db_health():
    if not os.path.exists(DB_FILE):
        return {'status': 'Critical', 'message': 'Database file missing.'}
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='stock_prices';"
            )
        if not cursor.fetchone():
            return {'status': 'Error', 'message': 'stock_prices table missing.'
                }
        cursor.execute('SELECT COUNT(*) FROM stock_prices;')
        count = cursor.fetchone()[0]
        cursor.execute('SELECT MAX(Date) FROM stock_prices;')
        latest = cursor.fetchone()[0]
        conn.close()
        return {'status': 'Healthy', 'message':
            f'Connected. {count} records stored. Latest: {latest}'}
    except Exception as e:
        return {'status': 'Error', 'message': str(e)}


def check_api_health():
    try:
        data = yf.download('^NSEI', period='1d', progress=False)
        if data.empty:
            return {'status': 'Warning', 'message':
                'API connected but returned no data.'}
        return {'status': 'Healthy', 'message':
            'Yahoo Finance API is responding.'}
    except Exception as e:
        return {'status': 'Critical', 'message':
            f'API Connection Failed: {str(e)}'}


def check_dependencies():
    deps = ['networkx', 'ripser', 'arch', 'community', 'sklearn', 'numpy',
        'pandas']
    results = {}
    for dep in deps:
        try:
            importlib.import_module(dep)
            results[dep] = 'OK'
        except ImportError:
            results[dep] = 'MISSING'
    return results


def get_system_report():
    return {'Database': check_db_health(), 'API': check_api_health(),
        'Dependencies': check_dependencies(), 'Timestamp': datetime.now().
        strftime('%Y-%m-%d %H:%M:%S')}


def prune_corrupted_data():
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        cursor.execute(
            'DELETE FROM stock_prices WHERE Close IS NULL OR Close = 0;')
        deleted = cursor.rowcount
        conn.commit()
        conn.close()
        return f'Cleaned {deleted} corrupted records.'
    except Exception as e:
        return f'Pruning failed: {e}'
