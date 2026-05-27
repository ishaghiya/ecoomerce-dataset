import os
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
from utils import setup_logger, load_data, OUTPUT_DIR, DATA_PROC_DIR

logger = setup_logger('explainability', os.path.join(DATA_PROC_DIR, '09_explainability.log'))

def run_explainability():
    logger.info("--- Starting Phase 9: Explainability ---")
    
    X_train = load_data(os.path.join(DATA_PROC_DIR, 'X_train.csv'))
    model_path = os.path.join(OUTPUT_DIR, 'advanced_xgb.pkl')
    
    if not os.path.exists(model_path):
        logger.error("XGBoost model not found. Cannot run SHAP explainability.")
        return
        
    model = joblib.load(model_path)
    
    # 1. Global Feature Importance (from model)
    logger.info("Extracting native feature importances...")
    importances = model.feature_importances_
    feat_imp_df = pd.DataFrame({
        'Feature': X_train.columns,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    feat_imp_df.to_csv(os.path.join(OUTPUT_DIR, 'feature_importance.csv'), index=False)
    
    # 2. SHAP Values
    logger.info("Calculating SHAP values...")
    # Use a sample for SHAP to avoid memory/time explosion
    X_sample = X_train.sample(n=min(1000, len(X_train)), random_state=42)
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    # Generate SHAP Summary Plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, show=False)
    
    reports_dir = os.path.join(os.path.dirname(DATA_PROC_DIR), '../reports')
    os.makedirs(reports_dir, exist_ok=True)
    plt.savefig(os.path.join(reports_dir, 'shap_summary.png'), bbox_inches='tight')
    plt.close()
    
    logger.info("--- Phase 9: Explainability Complete ---")

if __name__ == "__main__":
    run_explainability()
