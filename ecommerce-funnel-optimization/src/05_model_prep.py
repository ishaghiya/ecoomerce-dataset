import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from utils import setup_logger, load_data, save_data, DATA_PROC_DIR, OUTPUT_DIR

logger = setup_logger('model_prep', os.path.join(DATA_PROC_DIR, '05_model_prep.log'))

def prepare_data():
    logger.info("--- Starting Phase 5: Model Preparation ---")
    
    df = load_data(os.path.join(DATA_PROC_DIR, 'features_dataset.csv'))
    
    # Separate features and target
    target_col = 'is_abandoned'
    features = df.drop(columns=[target_col, 'user_id', 'product_id'])
    target = df[target_col]
    
    # Identify numeric and categorical columns
    numeric_features = features.select_dtypes(include=['int64', 'float64', 'int32']).columns.tolist()
    categorical_features = features.select_dtypes(include=['object', 'category']).columns.tolist()
    
    logger.info(f"Numeric features: {numeric_features}")
    logger.info(f"Categorical features: {categorical_features}")
    
    # Create preprocessing pipelines
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    # Train-Test Split (Stratified to handle class imbalance)
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )
    
    # Fit the preprocessor on training data and transform both
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Get feature names after preprocessing
    cat_feature_names = preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_features)
    feature_names = numeric_features + list(cat_feature_names)
    
    # Convert to DataFrames
    # Use dense format if matrix is sparse for compatibility with downstream tasks, but keep as numpy array if large
    if hasattr(X_train_processed, 'toarray'):
        X_train_processed = X_train_processed.toarray()
        X_test_processed = X_test_processed.toarray()
        
    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names)
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names)
    
    # Save processed splits
    save_data(X_train_df, os.path.join(DATA_PROC_DIR, 'X_train.csv'))
    save_data(X_test_df, os.path.join(DATA_PROC_DIR, 'X_test.csv'))
    save_data(pd.DataFrame(y_train), os.path.join(DATA_PROC_DIR, 'y_train.csv'))
    save_data(pd.DataFrame(y_test), os.path.join(DATA_PROC_DIR, 'y_test.csv'))
    
    # Save the preprocessor pipeline
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    joblib.dump(preprocessor, os.path.join(OUTPUT_DIR, 'preprocessor.pkl'))
    
    logger.info(f"Saved train size: {X_train.shape}, test size: {X_test.shape}")
    logger.info("--- Phase 5: Model Preparation Complete ---")

if __name__ == "__main__":
    prepare_data()
