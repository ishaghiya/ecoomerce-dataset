import os
import pandas as pd
import numpy as np
from utils import setup_logger, load_data, save_data, DATA_PROC_DIR, DATA_RAW_DIR

logger = setup_logger('feature_engineering', os.path.join(DATA_PROC_DIR, '04_feature_engineering.log'))

def engineer_features(funnel: pd.DataFrame, events: pd.DataFrame, users: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    logger.info("Engineering features...")
    df = funnel.copy()
    
    # Ensure events timestamp is datetime
    events['timestamp'] = pd.to_datetime(events['timestamp'])
    
    # 1. Cart Timing (Anchor for Leakage-Free History)
    logger.info("Calculating cart timestamps...")
    cart_events = events[events['event_type'] == 'cart']
    cart_times = cart_events.groupby(['user_id', 'product_id'])['timestamp'].min().reset_index()
    cart_times.rename(columns={'timestamp': 'cart_time'}, inplace=True)
    df = df.merge(cart_times, on=['user_id', 'product_id'], how='left')
    
    # Drop rows without a cart_time (shouldn't happen since funnel is filtered, but safety first)
    df = df.dropna(subset=['cart_time'])
    
    # 2. Behavioral Features
    logger.info("Calculating behavioral features...")
    df['view_count'] = df['view']
    df['cart_additions'] = df['cart']
    
    view_events = events[events['event_type'] == 'view']
    view_times = view_events.groupby(['user_id', 'product_id'])['timestamp'].min().reset_index()
    view_times.rename(columns={'timestamp': 'first_view_time'}, inplace=True)
    df = df.merge(view_times, on=['user_id', 'product_id'], how='left')
    
    # Time from first view to first cart addition (proxy for hesitation vs impulse)
    df['time_to_cart_mins'] = (df['cart_time'] - df['first_view_time']).dt.total_seconds() / 60.0
    df['time_to_cart_mins'] = df['time_to_cart_mins'].fillna(0) # if they carted without viewing
    df['time_to_cart_mins'] = df['time_to_cart_mins'].clip(lower=0) # ensure non-negative
    
    # 3. Product Features
    logger.info("Merging product features...")
    df = df.merge(products[['product_id', 'category', 'price']], on='product_id', how='left')
    
    # 4. User Features & Historical point-in-time features
    logger.info("Calculating point-in-time historical user features...")
    df = df.merge(users[['user_id', 'tenure_days', 'gender']], on='user_id', how='left')
    
    # To prevent leakage, we ONLY look at the user's past events BEFORE the current cart_time
    def get_user_history(row):
        uid = row['user_id']
        ctime = row['cart_time']
        
        # All events for this user BEFORE the cart time
        past_events = events[(events['user_id'] == uid) & (events['timestamp'] < ctime)]
        
        past_carts = (past_events['event_type'] == 'cart').sum()
        past_purchases = (past_events['event_type'] == 'purchase').sum()
        
        return pd.Series({
            'hist_cart_count': past_carts,
            'hist_purchase_count': past_purchases
        })
        
    history_df = df.apply(get_user_history, axis=1)
    df = pd.concat([df, history_df], axis=1)
    
    # Historical conversion rate (safe, point-in-time)
    df['hist_conversion_rate'] = np.where(
        df['hist_cart_count'] > 0,
        df['hist_purchase_count'] / df['hist_cart_count'],
        0
    )
    df['hist_conversion_rate'] = df['hist_conversion_rate'].clip(0, 1)
    
    # 5. Clean up
    cols_to_drop = ['view', 'cart', 'purchase', 'has_viewed', 'has_carted', 'has_purchased', 'cart_time', 'first_view_time']
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    
    logger.info(f"Feature engineering complete. Final shape: {df.shape}")
    return df

def run_feature_engineering():
    logger.info("--- Starting Phase 4: Feature Engineering (Leakage-Free Advanced) ---")
    
    funnel = load_data(os.path.join(DATA_PROC_DIR, 'funnel_base.csv'))
    events = load_data(os.path.join(DATA_PROC_DIR, 'cleaned_events.csv'))
    users = load_data(os.path.join(DATA_PROC_DIR, 'cleaned_users.csv'))
    
    products_path = os.path.join(DATA_RAW_DIR, 'products.csv')
    if os.path.exists(products_path):
        products = load_data(products_path)
    else:
        products = pd.DataFrame(columns=['product_id', 'category', 'price'])
    
    if funnel.empty or events.empty or users.empty:
        logger.error("Required datasets are missing.")
        return
        
    features_df = engineer_features(funnel, events, users, products)
    
    save_data(features_df, os.path.join(DATA_PROC_DIR, 'features_dataset.csv'))
    logger.info("--- Phase 4: Feature Engineering Complete ---")

if __name__ == "__main__":
    run_feature_engineering()
