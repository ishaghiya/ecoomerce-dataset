import pandas as pd
import numpy as np
import os
from typing import Dict, Any

from utils import setup_logger, load_data, save_data, DATA_RAW_DIR, OUTPUTS_RESULTS_DIR

# Initialize logger
logger = setup_logger('data_audit', os.path.join(OUTPUTS_RESULTS_DIR, '01_data_audit.log'))

def check_missing_values(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Calculates missing values and percentages for a dataframe."""
    logger.info(f"Checking missing values for {dataset_name}...")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({'missing_count': missing, 'missing_percentage': missing_pct})
    missing_df = missing_df[missing_df['missing_count'] > 0].sort_values(by='missing_percentage', ascending=False)
    
    if not missing_df.empty:
        logger.warning(f"Missing values found in {dataset_name}:\n{missing_df}")
    else:
        logger.info(f"No missing values in {dataset_name}.")
    
    return missing_df

def check_duplicates(df: pd.DataFrame, dataset_name: str, subset_cols: list = None) -> int:
    """Checks for duplicate rows."""
    logger.info(f"Checking duplicates in {dataset_name}...")
    dups = df.duplicated(subset=subset_cols).sum()
    if dups > 0:
        logger.warning(f"Found {dups} duplicates in {dataset_name}.")
    else:
        logger.info(f"No duplicates found in {dataset_name}.")
    return dups

def audit_event_types(events_df: pd.DataFrame) -> None:
    """Validates the standard funnel event types."""
    logger.info("Auditing event types...")
    expected_events = {'view', 'cart', 'checkout', 'purchase'}
    actual_events = set(events_df['event_type'].unique())
    
    if not actual_events.issubset(expected_events):
        unexpected = actual_events - expected_events
        logger.error(f"Unexpected event types found: {unexpected}")
    
    counts = events_df['event_type'].value_counts()
    logger.info(f"Event type distribution:\n{counts}")

def validate_timestamps(events_df: pd.DataFrame) -> None:
    """Ensures timestamps are valid and chronological."""
    logger.info("Validating timestamps...")
    # Attempt conversion if not already datetime
    if not pd.api.types.is_datetime64_any_dtype(events_df['timestamp']):
        events_df['timestamp'] = pd.to_datetime(events_df['timestamp'], errors='coerce')
    
    invalid_ts = events_df['timestamp'].isnull().sum()
    if invalid_ts > 0:
        logger.error(f"Found {invalid_ts} invalid timestamps.")
    else:
        logger.info("All timestamps are valid format.")
        
    min_date = events_df['timestamp'].min()
    max_date = events_df['timestamp'].max()
    logger.info(f"Data ranges from {min_date} to {max_date}")

def run_audit() -> Dict[str, Any]:
    """Main execution function for Phase 1."""
    logger.info("--- Starting Phase 1: Data Audit ---")
    
    # Load Data
    try:
        events = load_data(os.path.join(DATA_RAW_DIR, 'events.csv'))
        users = load_data(os.path.join(DATA_RAW_DIR, 'users.csv'))
        products = load_data(os.path.join(DATA_RAW_DIR, 'products.csv'))
    except FileNotFoundError as e:
        logger.error(f"Data loading failed: {e}")
        return {}

    # Basic Schema logging
    logger.info(f"Events shape: {events.shape}")
    logger.info(f"Users shape: {users.shape}")
    
    # 1. Missing Values
    check_missing_values(events, 'events')
    check_missing_values(users, 'users')
    
    # 2. Duplicates
    check_duplicates(events, 'events', subset_cols=['user_id', 'product_id', 'event_type', 'timestamp'])
    check_duplicates(users, 'users', subset_cols=['user_id'])
    
    # 3. Event Type Audit
    audit_event_types(events)
    
    # 4. Timestamp Validation
    validate_timestamps(events)
    
    logger.info("--- Phase 1: Data Audit Complete ---")
    
    return {
        "events_count": len(events),
        "users_count": len(users)
    }

if __name__ == "__main__":
    run_audit()