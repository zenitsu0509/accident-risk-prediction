"""
Configuration file for the MLOps project
"""

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
MODELS_DIR = BASE_DIR / 'models'
NOTEBOOKS_DIR = BASE_DIR / 'notebooks'
SRC_DIR = BASE_DIR / 'src'

# Data paths
TRAIN_DATA_PATH = DATA_DIR / 'train.csv'
TEST_DATA_PATH = DATA_DIR / 'test.csv'
SUBMISSION_PATH = DATA_DIR / 'sample_submission.csv'

# Model paths
PREPROCESSOR_PATH = MODELS_DIR / 'preprocessor.pkl'
BEST_MODEL_PATH = MODELS_DIR / 'best_model.pkl'

# MLflow settings
MLFLOW_TRACKING_URI = "file:./mlruns"
EXPERIMENT_NAME = "accident_risk_prediction"

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Model configurations
MODEL_CONFIGS = {
    'random_forest': {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    },
    'xgboost': {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0]
    },
    'lightgbm': {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7, -1],
        'learning_rate': [0.01, 0.05, 0.1],
        'num_leaves': [31, 50, 70],
        'subsample': [0.8, 0.9, 1.0]
    }
}

# Evaluation metrics
METRICS = ['rmse', 'mae', 'r2']

# Create directories if they don't exist
MODELS_DIR.mkdir(exist_ok=True, parents=True)
NOTEBOOKS_DIR.mkdir(exist_ok=True, parents=True)
