"""
utils.py — Centralized Configuration & Shared Utilities
=========================================================
This module is the single source of truth for:
  - All directory paths (no magic strings in phase scripts)
  - Column name constants (prevents typo-driven bugs at scale)
  - Shared helper functions (logging, I/O, timing, metrics)

Production principle: Centralizing config here means a single change
propagates through all 10 phases — critical for maintainability.
"""

import os
import time
import logging
import contextlib
from typing import Optional, List

import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# DIRECTORY PATHS  (Resolved relative to this file → portable across machines)
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR            = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR        = os.path.join(BASE_DIR, 'data', 'raw')
DATA_PROC_DIR       = os.path.join(BASE_DIR, 'data', 'processed')
OUTPUTS_MODELS_DIR  = os.path.join(BASE_DIR, 'outputs', 'models')
OUTPUTS_CHARTS_DIR  = os.path.join(BASE_DIR, 'outputs', 'charts')
OUTPUTS_RESULTS_DIR = os.path.join(BASE_DIR, 'outputs', 'results')
REPORTS_DIR         = os.path.join(BASE_DIR, 'reports')
OUTPUT_DIR          = os.path.join(BASE_DIR, 'outputs')

# ─────────────────────────────────────────────────────────────────────────────
# COLUMN CONSTANTS  (Prevents string typos in merges and groupbys)
# ─────────────────────────────────────────────────────────────────────────────
COL_USER_ID     = 'user_id'
COL_PRODUCT_ID  = 'product_id'
COL_EVENT_TYPE  = 'event_type'
COL_TIMESTAMP   = 'timestamp'
COL_ABANDONED   = 'abandoned'
COL_PRICE       = 'price'
COL_RATING      = 'rating'
COL_GENDER      = 'gender'
COL_SIGNUP_DATE = 'signup_date'
COL_TENURE_DAYS = 'tenure_days'
COL_CATEGORY    = 'category'
COL_ABANDON_PROB = 'abandon_probability'
COL_REVENUE_RISK = 'revenue_at_risk'
COL_RISK_TIER    = 'risk_tier'

# Valid funnel event stages (ordered by progression)
FUNNEL_EVENTS = ['view', 'cart', 'checkout', 'purchase']
FUNNEL_RANKS  = {e: i + 1 for i, e in enumerate(FUNNEL_EVENTS)}  # {'view':1, ...}

# Model artifacts registry — single place to maintain file names
MODEL_REGISTRY = {
    'logistic_regression': 'logistic_regression.pkl',
    'decision_tree':       'decision_tree.pkl',
    'random_forest':       'random_forest.pkl',
    'xgboost':             'xgboost.pkl',
    'lightgbm':            'lightgbm.pkl',
}

# Best-model preference order for Phase 10 (highest → lowest priority)
BEST_MODEL_PREFERENCE = ['xgboost.pkl', 'lightgbm.pkl', 'random_forest.pkl',
                          'decision_tree.pkl', 'logistic_regression.pkl']


# ─────────────────────────────────────────────────────────────────────────────
# DIRECTORY INITIALISATION  (Idempotent — safe to call multiple times)
# ─────────────────────────────────────────────────────────────────────────────
def ensure_dir(directory: str) -> None:
    """Creates a directory (and all parents) if it doesn't already exist."""
    os.makedirs(directory, exist_ok=True)


for _d in [DATA_RAW_DIR, DATA_PROC_DIR,
           OUTPUTS_MODELS_DIR, OUTPUTS_CHARTS_DIR,
           OUTPUTS_RESULTS_DIR, REPORTS_DIR]:
    ensure_dir(_d)


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
def setup_logger(name: str,
                 log_file: Optional[str] = None,
                 level: int = logging.INFO) -> logging.Logger:
    """
    Returns a configured logger that writes to both console and (optionally)
    a file. Guard against duplicate handlers so calling this more than once
    per process is safe.

    Args:
        name:     Unique logger name (typically the phase name).
        log_file: Absolute path for the log file. Pass None to skip.
        level:    Python logging level (default INFO).
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        fmt = logging.Formatter(
            '%(asctime)s | %(name)-20s | %(levelname)-8s | %(message)s',
            datefmt='%H:%M:%S'
        )
        # Console handler
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)

        # File handler
        if log_file:
            ensure_dir(os.path.dirname(log_file))
            fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
            fh.setFormatter(fmt)
            logger.addHandler(fh)

    return logger


# ─────────────────────────────────────────────────────────────────────────────
# DATA I/O
# ─────────────────────────────────────────────────────────────────────────────
def load_data(filepath: str, **kwargs) -> pd.DataFrame:
    """
    Safely loads a CSV file into a DataFrame.

    Raises:
        FileNotFoundError: if the file doesn't exist (fail-fast, loud error).
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"[load_data] Required file not found:\n  {filepath}\n"
            "  → Run earlier pipeline phases first, or generate mock data."
        )
    return pd.read_csv(filepath, **kwargs)


def save_data(df: pd.DataFrame, filepath: str, **kwargs) -> None:
    """
    Safely saves a DataFrame to CSV. Creates parent directories if needed.
    Index is never written (prevents unnamed index columns downstream).
    """
    ensure_dir(os.path.dirname(filepath))
    df.to_csv(filepath, index=False, **kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# TIMING UTILITY
# ─────────────────────────────────────────────────────────────────────────────
@contextlib.contextmanager
def timer(logger: logging.Logger, label: str):
    """
    Context manager that logs the wall-clock time of a code block.

    Usage:
        with timer(logger, "feature join"):
            df = df.merge(other, on='user_id')
    """
    t0 = time.time()
    yield
    elapsed = time.time() - t0
    logger.info(f"[TIMER] {label}: {elapsed:.2f}s")


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def assert_required_columns(df: pd.DataFrame,
                             required: List[str],
                             context: str = "") -> None:
    """
    Raises a ValueError if any required columns are missing from df.
    Prevents cryptic KeyErrors deep inside transformations.

    Args:
        df:       DataFrame to validate.
        required: List of column names that must exist.
        context:  Human-readable label (e.g., 'events after preprocessing').
    """
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(
            f"[assert_required_columns] Missing columns in '{context}': {missing}\n"
            f"  Present columns: {list(df.columns)}"
        )
