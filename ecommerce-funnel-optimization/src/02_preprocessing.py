import os
import pandas as pd
from utils import setup_logger, load_data, save_data, DATA_RAW_DIR, DATA_PROC_DIR

logger = setup_logger('preprocessing', os.path.join(DATA_PROC_DIR, '02_preprocessing.log'))

def clean_events(events: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the events dataframe by:
    1. Converting timestamps.
    2. Filtering invalid event types.
    3. Dropping duplicates.
    4. Sorting by user and time.
    """
    logger.info("Cleaning events dataset...")
    
    # 1. Datetime conversion
    events['timestamp'] = pd.to_datetime(events['timestamp'], errors='coerce')
    initial_len = len(events)
    events = events.dropna(subset=['timestamp'])
    if len(events) < initial_len:
        logger.warning(f"Dropped {initial_len - len(events)} events due to invalid timestamps.")

    # 2. Invalid event filtering
    valid_events = ['view', 'cart', 'purchase']
    initial_len = len(events)
    events = events[events['event_type'].isin(valid_events)]
    if len(events) < initial_len:
        logger.warning(f"Dropped {initial_len - len(events)} events due to invalid event types.")

    # 3. Duplicate removal
    # Sometimes double-clicks or tracking bugs cause duplicate identical events.
    initial_len = len(events)
    events = events.drop_duplicates(subset=['user_id', 'product_id', 'event_type', 'timestamp'])
    if len(events) < initial_len:
        logger.info(f"Dropped {initial_len - len(events)} duplicate events.")
        
    # 4. Sort by user and time (Crucial for sequential funnel analysis)
    events = events.sort_values(by=['user_id', 'timestamp']).reset_index(drop=True)
    return events

def clean_users_and_add_tenure(users: pd.DataFrame, max_date: pd.Timestamp) -> pd.DataFrame:
    """
    Cleans user data and calculates tenure based on the latest date in events.
    """
    logger.info("Cleaning users and calculating tenure...")
    
    users['signup_date'] = pd.to_datetime(users['signup_date'], errors='coerce')
    
    # Fill missing or invalid signup dates with the median
    if users['signup_date'].isnull().any():
        median_date = users['signup_date'].dropna().median()
        users['signup_date'] = users['signup_date'].fillna(median_date)
        
    # Calculate tenure in days relative to the max_date observed in events
    users['tenure_days'] = (max_date - users['signup_date']).dt.days
    
    # Cap negative tenure to 0 (in case of data anomalies where signup date is > max event date)
    users['tenure_days'] = users['tenure_days'].clip(lower=0)
    
    return users

def run_preprocessing():
    logger.info("--- Starting Phase 2: Preprocessing ---")
    
    events_path = os.path.join(DATA_RAW_DIR, 'events.csv')
    users_path = os.path.join(DATA_RAW_DIR, 'users.csv')
    
    if not os.path.exists(events_path) or not os.path.exists(users_path):
        logger.error("Raw data files not found. Please ensure events.csv and users.csv are in data/raw/")
        return

    events = load_data(events_path)
    users = load_data(users_path)
    
    cleaned_events = clean_events(events)
    
    # Get max date to compute user tenure up to the "current" analysis point
    max_event_date = cleaned_events['timestamp'].max()
    cleaned_users = clean_users_and_add_tenure(users, max_event_date)
    
    # Save processed datasets
    save_data(cleaned_events, os.path.join(DATA_PROC_DIR, 'cleaned_events.csv'))
    save_data(cleaned_users, os.path.join(DATA_PROC_DIR, 'cleaned_users.csv'))
    
    logger.info(f"Saved cleaned_events.csv ({len(cleaned_events)} rows)")
    logger.info(f"Saved cleaned_users.csv ({len(cleaned_users)} rows)")
    logger.info("--- Phase 2: Preprocessing Complete ---")

if __name__ == "__main__":
    run_preprocessing()
