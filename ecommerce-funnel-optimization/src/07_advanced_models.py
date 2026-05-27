import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from utils import setup_logger, load_data, OUTPUT_DIR, DATA_PROC_DIR

logger = setup_logger('advanced_models', os.path.join(DATA_PROC_DIR, '07_advanced_models.log'))

def train_advanced_models():
    logger.info("--- Starting Phase 7: Advanced Models ---")
    
    X_train = load_data(os.path.join(DATA_PROC_DIR, 'X_train.csv'))
    y_train = load_data(os.path.join(DATA_PROC_DIR, 'y_train.csv')).values.ravel()
    
    # Estimate scale_pos_weight for XGBoost imbalanced data handling
    # scale_pos_weight = count(negative examples) / count(positive examples)
    neg_count = sum(y_train == 0)
    pos_count = sum(y_train == 1)
    spw = neg_count / pos_count if pos_count > 0 else 1.0
    
    # 1. Random Forest
    logger.info("Training Random Forest...")
    rf_model = RandomForestClassifier(random_state=42, class_weight='balanced', n_estimators=100, max_depth=10)
    rf_model.fit(X_train, y_train)
    joblib.dump(rf_model, os.path.join(OUTPUT_DIR, 'advanced_rf.pkl'))
    
    # 2. XGBoost
    logger.info(f"Training XGBoost (scale_pos_weight={spw:.2f})...")
    xgb_model = xgb.XGBClassifier(
        random_state=42, 
        scale_pos_weight=spw,
        eval_metric='auc',
        max_depth=6,
        learning_rate=0.1
    )
    xgb_model.fit(X_train, y_train)
    joblib.dump(xgb_model, os.path.join(OUTPUT_DIR, 'advanced_xgb.pkl'))
    
    logger.info("--- Phase 7: Advanced Models Complete ---")

if __name__ == "__main__":
    train_advanced_models()
