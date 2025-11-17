"""
Model Training with MLflow Tracking
Train multiple models and track experiments using MLflow
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from preprocessing import DataPreprocessor
from config import *


class ModelTrainer:
    """
    Train and evaluate multiple models with MLflow tracking
    """
    
    def __init__(self, experiment_name=EXPERIMENT_NAME):
        """Initialize trainer with MLflow experiment"""
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(experiment_name)
        self.experiment_name = experiment_name
        self.best_model = None
        self.best_score = float('inf')
        self.best_model_name = None
        
    def get_models(self):
        """Define models to train"""
        models = {
            'Random Forest': RandomForestRegressor(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ),
            'XGBoost': XGBRegressor(
                n_estimators=200,
                max_depth=7,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ),
            'LightGBM': LGBMRegressor(
                n_estimators=200,
                max_depth=7,
                learning_rate=0.05,
                num_leaves=50,
                subsample=0.8,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=-1
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                random_state=RANDOM_STATE
            ),
            'Ridge Regression': Ridge(
                alpha=1.0,
                random_state=RANDOM_STATE
            ),
            'Lasso Regression': Lasso(
                alpha=0.01,
                random_state=RANDOM_STATE
            )
        }
        return models
    
    def calculate_metrics(self, y_true, y_pred):
        """Calculate regression metrics"""
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        return {
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }
    
    def train_model(self, model_name, model, X_train, y_train, X_val, y_val):
        """
        Train a single model and log to MLflow
        
        Args:
            model_name: Name of the model
            model: Model instance
            X_train, y_train: Training data
            X_val, y_val: Validation data
            
        Returns:
            Trained model and validation metrics
        """
        print(f"\n{'='*60}")
        print(f"Training {model_name}...")
        print(f"{'='*60}")
        
        with mlflow.start_run(run_name=model_name):
            # Log model parameters
            if hasattr(model, 'get_params'):
                params = model.get_params()
                for param, value in params.items():
                    mlflow.log_param(param, value)
            
            # Train model
            model.fit(X_train, y_train)
            
            # Predictions
            train_pred = model.predict(X_train)
            val_pred = model.predict(X_val)
            
            # Calculate metrics
            train_metrics = self.calculate_metrics(y_train, train_pred)
            val_metrics = self.calculate_metrics(y_val, val_pred)
            
            # Log metrics
            for metric_name, metric_value in train_metrics.items():
                mlflow.log_metric(f'train_{metric_name}', metric_value)
            
            for metric_name, metric_value in val_metrics.items():
                mlflow.log_metric(f'val_{metric_name}', metric_value)
            
            # Cross-validation score
            cv_scores = cross_val_score(
                model, X_train, y_train, 
                cv=CV_FOLDS, 
                scoring='neg_root_mean_squared_error',
                n_jobs=-1
            )
            cv_rmse = -cv_scores.mean()
            cv_std = cv_scores.std()
            
            mlflow.log_metric('cv_rmse_mean', cv_rmse)
            mlflow.log_metric('cv_rmse_std', cv_std)
            
            # Log model
            mlflow.sklearn.log_model(model, "model")
            
            # Print results
            print(f"\n{model_name} Results:")
            print(f"  Train RMSE: {train_metrics['rmse']:.6f}")
            print(f"  Train MAE:  {train_metrics['mae']:.6f}")
            print(f"  Train R2:   {train_metrics['r2']:.6f}")
            print(f"  Val RMSE:   {val_metrics['rmse']:.6f}")
            print(f"  Val MAE:    {val_metrics['mae']:.6f}")
            print(f"  Val R2:     {val_metrics['r2']:.6f}")
            print(f"  CV RMSE:    {cv_rmse:.6f} (+/- {cv_std:.6f})")
            
            # Track best model
            if val_metrics['rmse'] < self.best_score:
                self.best_score = val_metrics['rmse']
                self.best_model = model
                self.best_model_name = model_name
                print(f"\n  🌟 New best model!")
            
            return model, val_metrics
    
    def train_all_models(self, X_train, y_train, X_val, y_val):
        """
        Train all models and compare performance
        
        Returns:
            Dictionary of trained models and their metrics
        """
        models = self.get_models()
        results = {}
        
        print(f"\n{'='*60}")
        print(f"Training {len(models)} models with MLflow tracking")
        print(f"Experiment: {self.experiment_name}")
        print(f"{'='*60}")
        
        for model_name, model in models.items():
            trained_model, metrics = self.train_model(
                model_name, model, X_train, y_train, X_val, y_val
            )
            results[model_name] = {
                'model': trained_model,
                'metrics': metrics
            }
        
        # Summary
        print(f"\n{'='*60}")
        print(f"TRAINING SUMMARY")
        print(f"{'='*60}")
        print(f"\nModel Performance Comparison (Validation RMSE):\n")
        
        sorted_results = sorted(
            results.items(), 
            key=lambda x: x[1]['metrics']['rmse']
        )
        
        for i, (name, result) in enumerate(sorted_results, 1):
            rmse = result['metrics']['rmse']
            mae = result['metrics']['mae']
            r2 = result['metrics']['r2']
            best_marker = " ⭐ BEST" if name == self.best_model_name else ""
            print(f"{i}. {name:20s} - RMSE: {rmse:.6f}, MAE: {mae:.6f}, R2: {r2:.6f}{best_marker}")
        
        print(f"\n{'='*60}")
        print(f"Best Model: {self.best_model_name}")
        print(f"Best Validation RMSE: {self.best_score:.6f}")
        print(f"{'='*60}")
        
        return results
    
    def save_best_model(self, filepath=BEST_MODEL_PATH):
        """Save the best model to disk"""
        if self.best_model is not None:
            filepath.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.best_model, filepath)
            print(f"\n✓ Best model ({self.best_model_name}) saved to {filepath}")
        else:
            print("No model has been trained yet!")
    
    def load_model(self, filepath=BEST_MODEL_PATH):
        """Load a saved model"""
        self.best_model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")
        return self.best_model


def main():
    """Main training pipeline"""
    print("="*80)
    print("ACCIDENT RISK PREDICTION - MODEL TRAINING WITH MLFLOW")
    print("="*80)
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Load data
    print("\n1. Loading data...")
    train_df, _ = preprocessor.load_data(TRAIN_DATA_PATH)
    
    # Preprocess
    print("\n2. Preprocessing data...")
    train_processed = preprocessor.preprocess(train_df, is_train=True, scale=True)
    
    # Split data
    print("\n3. Splitting data...")
    X_train, X_val, y_train, y_val = preprocessor.prepare_train_test_split(
        train_processed, 
        test_size=TEST_SIZE, 
        random_state=RANDOM_STATE
    )
    
    # Save preprocessor
    print("\n4. Saving preprocessor...")
    preprocessor.save_preprocessor(PREPROCESSOR_PATH)
    
    # Train models
    print("\n5. Training models...")
    trainer = ModelTrainer(experiment_name=EXPERIMENT_NAME)
    results = trainer.train_all_models(X_train, y_train, X_val, y_val)
    
    # Save best model
    print("\n6. Saving best model...")
    trainer.save_best_model(BEST_MODEL_PATH)
    
    print("\n✓ Training pipeline completed successfully!")
    print(f"\nView MLflow UI with: mlflow ui")
    print(f"MLflow tracking URI: {MLFLOW_TRACKING_URI}")
    

if __name__ == '__main__':
    main()
