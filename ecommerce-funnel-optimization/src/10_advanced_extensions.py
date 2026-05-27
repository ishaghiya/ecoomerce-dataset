import os
import pandas as pd
import numpy as np
import joblib
from utils import setup_logger, load_data, OUTPUT_DIR, DATA_PROC_DIR

logger = setup_logger('advanced_extensions', os.path.join(DATA_PROC_DIR, '10_advanced_extensions.log'))

def build_product_layer():
    """
    Phase 10: Product Layer - Actionable interventions based on model predictions.
    Calculates revenue-at-risk and creates an intervention priority queue.
    """
    logger.info("--- Starting Phase 10: Product Layer ---")
    
    # Load raw funnel to map back to users and products
    funnel = load_data(os.path.join(DATA_PROC_DIR, 'funnel_base.csv'))
    
    # Load features to get predictions
    # Note: In a real pipeline, we would score current ACTIVE carts.
    # Here, we score the entire dataset to demonstrate the priority queue.
    features_df = load_data(os.path.join(DATA_PROC_DIR, 'features_dataset.csv'))
    
    model_path = os.path.join(OUTPUT_DIR, 'advanced_xgb.pkl')
    preprocessor_path = os.path.join(OUTPUT_DIR, 'preprocessor.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(preprocessor_path):
        logger.error("Model or preprocessor missing.")
        return
        
    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    
    X_raw = features_df.drop(columns=['is_abandoned', 'user_id', 'product_id'])
    X_processed = preprocessor.transform(X_raw)
    
    # Get abandonment probabilities
    abandonment_probs = model.predict_proba(X_processed)[:, 1]
    
    # Build intervention DataFrame
    intervention_df = features_df[['user_id', 'product_id']].copy()
    intervention_df['abandon_probability'] = abandonment_probs
    
    # Mocking a product price for Revenue-at-Risk calculation 
    # (In reality, this would be joined from a products.csv table)
    np.random.seed(42)
    intervention_df['cart_value'] = np.random.uniform(10.0, 500.0, size=len(intervention_df))
    
    # 1. Calculate Revenue at Risk
    # Expected Loss = Probability of Abandonment * Cart Value
    intervention_df['revenue_at_risk'] = intervention_df['abandon_probability'] * intervention_df['cart_value']
    
    # 2. Define Intervention Tiers
    def assign_tier(prob):
        if prob > 0.8:
            return 'High Risk - Instant Discount (10%)'
        elif prob > 0.5:
            return 'Medium Risk - Free Shipping Offer'
        else:
            return 'Low Risk - No Action (Save Margin)'
            
    intervention_df['intervention_tier'] = intervention_df['abandon_probability'].apply(assign_tier)
    
    # 3. Create Priority Queue (Sort by Highest Revenue at Risk)
    priority_queue = intervention_df.sort_values(by='revenue_at_risk', ascending=False)
    
    reports_dir = os.path.join(os.path.dirname(DATA_PROC_DIR), '../reports')
    os.makedirs(reports_dir, exist_ok=True)
    
    priority_queue.head(1000).to_csv(os.path.join(reports_dir, 'intervention_priority_queue.csv'), index=False)
    
    logger.info(f"Generated priority queue with {len(priority_queue)} scored carts.")
    logger.info("--- Phase 10: Product Layer Complete ---")

if __name__ == "__main__":
    build_product_layer()
