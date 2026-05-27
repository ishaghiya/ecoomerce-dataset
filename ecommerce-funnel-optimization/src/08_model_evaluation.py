import os
import pandas as pd
import numpy as np
import joblib
import json
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
from utils import setup_logger, load_data, OUTPUT_DIR, DATA_PROC_DIR

logger = setup_logger('model_evaluation', os.path.join(DATA_PROC_DIR, '08_model_evaluation.log'))

def evaluate_models():
    logger.info("--- Starting Phase 8: Model Evaluation ---")
    
    X_test = load_data(os.path.join(DATA_PROC_DIR, 'X_test.csv'))
    y_test = load_data(os.path.join(DATA_PROC_DIR, 'y_test.csv')).values.ravel()
    
    models_to_eval = {
        'Logistic Regression': 'baseline_lr.pkl',
        'Decision Tree': 'baseline_dt.pkl',
        'Random Forest': 'advanced_rf.pkl',
        'XGBoost': 'advanced_xgb.pkl'
    }
    
    results = {}
    reports_dir = os.path.join(os.path.dirname(DATA_PROC_DIR), '../reports')
    os.makedirs(reports_dir, exist_ok=True)
    
    for model_name, file_name in models_to_eval.items():
        model_path = os.path.join(OUTPUT_DIR, file_name)
        if not os.path.exists(model_path):
            logger.warning(f"Model {file_name} not found. Skipping.")
            continue
            
        model = joblib.load(model_path)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred
        
        auc = roc_auc_score(y_test, y_prob)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred).tolist()
        
        results[model_name] = {
            'ROC_AUC': float(auc),
            'Precision': float(precision),
            'Recall': float(recall),
            'F1': float(f1),
            'Confusion_Matrix': cm
        }
        
        logger.info(f"[{model_name}] AUC: {auc:.4f} | F1: {f1:.4f} | Recall: {recall:.4f}")
    
    # Save evaluation results
    with open(os.path.join(reports_dir, 'evaluation_metrics.json'), 'w') as f:
        json.dump(results, f, indent=4)
        
    logger.info("--- Phase 8: Model Evaluation Complete ---")

if __name__ == "__main__":
    evaluate_models()
