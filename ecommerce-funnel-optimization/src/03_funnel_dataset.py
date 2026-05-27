import os
import pandas as pd
import numpy as np
from utils import setup_logger, load_data, save_data, DATA_PROC_DIR

logger = setup_logger('funnel_dataset', os.path.join(DATA_PROC_DIR, '03_funnel_dataset.log'))

def build_funnel(events: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs a user-product funnel dataset and defines the abandonment target.
    """
    logger.info("Building user-product funnel...")
    
    # Create pivot table of event counts per user per product
    # We use size to count occurrences of each event type
    funnel = events.groupby(['user_id', 'product_id', 'event_type']).size().unstack(fill_value=0).reset_index()
    
    # Ensure all required columns exist even if no events of that type occurred
    for col in ['view', 'cart', 'purchase']:
        if col not in funnel.columns:
            funnel[col] = 0
            
    # Funnel stage flags (binary: did they perform the action at least once?)
    funnel['has_viewed'] = (funnel['view'] > 0).astype(int)
    funnel['has_carted'] = (funnel['cart'] > 0).astype(int)
    funnel['has_purchased'] = (funnel['purchase'] > 0).astype(int)
    
    # Filter to only users who at least added to cart (we are predicting CART abandonment)
    # If they didn't add to cart, they can't abandon a cart.
    funnel = funnel[funnel['has_carted'] == 1].copy()
    
    # Target Variable: Cart Abandonment
    # Abandoned = added to cart BUT did not purchase
    funnel['is_abandoned'] = ((funnel['has_carted'] == 1) & (funnel['has_purchased'] == 0)).astype(int)
    
    logger.info(f"Funnel shape after filtering for cart users: {funnel.shape}")
    logger.info(f"Abandonment rate: {funnel['is_abandoned'].mean():.2%}")
    
    return funnel

def run_funnel_creation():
    logger.info("--- Starting Phase 3: Funnel Dataset Construction ---")
    events_path = os.path.join(DATA_PROC_DIR, 'cleaned_events.csv')
    
    if not os.path.exists(events_path):
        logger.error("cleaned_events.csv not found. Run Phase 2 first.")
        return
        
    events = load_data(events_path)
    funnel_df = build_funnel(events)
    
    save_data(funnel_df, os.path.join(DATA_PROC_DIR, 'funnel_base.csv'))
    logger.info("--- Phase 3: Funnel Dataset Complete ---")

if __name__ == "__main__":
    run_funnel_creation()
