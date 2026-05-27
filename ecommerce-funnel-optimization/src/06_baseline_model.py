import os
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from utils import setup_logger, load_data, OUTPUT_DIR, DATA_PROC_DIR

logger = setup_logger('baseline_model', os.path.join(DATA_PROC_DIR, '06_baseline_model.log'))

def train_baselines():
    logger.info("--- Starting Phase 6: Baseline Models ---")
    
    X_train = load_data(os.path.join(DATA_PROC_DIR, 'X_train.csv'))
    y_train = load_data(os.path.join(DATA_PROC_DIR, 'y_train.csv')).values.ravel()
    
    # 1. Logistic Regression (Linear Baseline)
    logger.info("Training Logistic Regression...")
    lr_model = LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)
    lr_model.fit(X_train, y_train)
    joblib.dump(lr_model, os.path.join(OUTPUT_DIR, 'baseline_lr.pkl'))
    
    # 2. Decision Tree (Non-Linear Baseline)
    logger.info("Training Decision Tree...")
    dt_model = DecisionTreeClassifier(random_state=42, class_weight='balanced', max_depth=5)
    dt_model.fit(X_train, y_train)
    joblib.dump(dt_model, os.path.join(OUTPUT_DIR, 'baseline_dt.pkl'))
    
    logger.info("--- Phase 6: Baseline Models Complete ---")

if __name__ == "__main__":
    train_baselines()
