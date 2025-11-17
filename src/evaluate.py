"""
Model Evaluation and Analysis
Generate detailed evaluation reports and visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from preprocessing import DataPreprocessor
from config import *


class ModelEvaluator:
    """
    Evaluate model performance and generate reports
    """
    
    def __init__(self, model, preprocessor):
        """
        Initialize evaluator
        
        Args:
            model: Trained model
            preprocessor: Fitted preprocessor
        """
        self.model = model
        self.preprocessor = preprocessor
        
    def evaluate(self, X, y, dataset_name='Test'):
        """
        Evaluate model on a dataset
        
        Args:
            X: Features
            y: Target
            dataset_name: Name for display
            
        Returns:
            Dictionary of metrics
        """
        # Predictions
        y_pred = self.model.predict(X)
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        
        # Calculate additional metrics
        mape = np.mean(np.abs((y - y_pred) / y)) * 100
        residuals = y - y_pred
        
        metrics = {
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'mape': mape,
            'residuals': residuals,
            'predictions': y_pred,
            'actuals': y
        }
        
        # Print metrics
        print(f"\n{dataset_name} Set Metrics:")
        print(f"  RMSE: {rmse:.6f}")
        print(f"  MAE:  {mae:.6f}")
        print(f"  R2:   {r2:.6f}")
        print(f"  MAPE: {mape:.2f}%")
        
        return metrics
    
    def plot_predictions(self, y_true, y_pred, title='Predictions vs Actual'):
        """Plot predicted vs actual values"""
        plt.figure(figsize=(12, 5))
        
        # Scatter plot
        plt.subplot(1, 2, 1)
        plt.scatter(y_true, y_pred, alpha=0.3, s=10)
        plt.plot([y_true.min(), y_true.max()], 
                [y_true.min(), y_true.max()], 
                'r--', lw=2, label='Perfect Prediction')
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title(f'{title}\nPredicted vs Actual')
        plt.legend()
        plt.grid(alpha=0.3)
        
        # Residual plot
        plt.subplot(1, 2, 2)
        residuals = y_true - y_pred
        plt.scatter(y_pred, residuals, alpha=0.3, s=10)
        plt.axhline(y=0, color='r', linestyle='--', lw=2)
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title(f'{title}\nResidual Plot')
        plt.grid(alpha=0.3)
        
        plt.tight_layout()
        return plt.gcf()
    
    def plot_residuals_distribution(self, residuals, title='Residuals Distribution'):
        """Plot residuals distribution"""
        plt.figure(figsize=(12, 5))
        
        # Histogram
        plt.subplot(1, 2, 1)
        plt.hist(residuals, bins=50, edgecolor='black', alpha=0.7)
        plt.axvline(residuals.mean(), color='r', linestyle='--', 
                   label=f'Mean: {residuals.mean():.6f}')
        plt.xlabel('Residuals')
        plt.ylabel('Frequency')
        plt.title(f'{title}\nHistogram')
        plt.legend()
        plt.grid(alpha=0.3)
        
        # Q-Q plot
        plt.subplot(1, 2, 2)
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=plt)
        plt.title(f'{title}\nQ-Q Plot')
        plt.grid(alpha=0.3)
        
        plt.tight_layout()
        return plt.gcf()
    
    def plot_error_distribution(self, y_true, y_pred):
        """Plot error distribution by prediction range"""
        errors = np.abs(y_true - y_pred)
        
        # Create prediction bins
        bins = np.linspace(y_pred.min(), y_pred.max(), 11)
        bin_indices = np.digitize(y_pred, bins)
        
        plt.figure(figsize=(12, 6))
        
        # Box plot of errors by prediction range
        data_to_plot = [errors[bin_indices == i] for i in range(1, len(bins))]
        plt.boxplot(data_to_plot, labels=[f'{bins[i]:.2f}-{bins[i+1]:.2f}' 
                                          for i in range(len(bins)-1)])
        plt.xlabel('Prediction Range')
        plt.ylabel('Absolute Error')
        plt.title('Error Distribution by Prediction Range')
        plt.xticks(rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        return plt.gcf()
    
    def feature_importance(self, X, feature_names=None):
        """
        Plot feature importance if available
        
        Args:
            X: Feature matrix
            feature_names: List of feature names
        """
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            
            if feature_names is None:
                feature_names = [f'Feature {i}' for i in range(len(importances))]
            
            # Sort by importance
            indices = np.argsort(importances)[::-1]
            
            plt.figure(figsize=(12, 8))
            plt.barh(range(len(importances)), importances[indices], alpha=0.7)
            plt.yticks(range(len(importances)), [feature_names[i] for i in indices])
            plt.xlabel('Importance')
            plt.title('Feature Importance')
            plt.gca().invert_yaxis()
            plt.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            
            return plt.gcf(), dict(zip(
                [feature_names[i] for i in indices],
                importances[indices]
            ))
        else:
            print("Model doesn't have feature_importances_ attribute")
            return None, None
    
    def generate_report(self, X_val, y_val, output_dir='reports'):
        """
        Generate comprehensive evaluation report
        
        Args:
            X_val: Validation features
            y_val: Validation target
            output_dir: Directory to save plots
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)
        
        print("\n" + "="*60)
        print("GENERATING EVALUATION REPORT")
        print("="*60)
        
        # Evaluate
        metrics = self.evaluate(X_val, y_val, 'Validation')
        
        # Plot predictions
        print("\nGenerating prediction plots...")
        fig1 = self.plot_predictions(
            metrics['actuals'], 
            metrics['predictions'],
            'Validation Set'
        )
        fig1.savefig(output_path / 'predictions_vs_actual.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot residuals
        print("Generating residual plots...")
        fig2 = self.plot_residuals_distribution(
            metrics['residuals'],
            'Validation Set'
        )
        fig2.savefig(output_path / 'residuals_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot error distribution
        print("Generating error distribution plots...")
        fig3 = self.plot_error_distribution(
            metrics['actuals'],
            metrics['predictions']
        )
        fig3.savefig(output_path / 'error_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Feature importance
        print("Generating feature importance plot...")
        fig4, importance_dict = self.feature_importance(X_val, X_val.columns.tolist())
        if fig4:
            fig4.savefig(output_path / 'feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"\n✓ Evaluation report saved to {output_path}")
        print(f"  - predictions_vs_actual.png")
        print(f"  - residuals_distribution.png")
        print(f"  - error_distribution.png")
        if fig4:
            print(f"  - feature_importance.png")
        
        return metrics


def main():
    """Main evaluation pipeline"""
    print("="*80)
    print("MODEL EVALUATION")
    print("="*80)
    
    # Load preprocessor
    print("\n1. Loading preprocessor...")
    preprocessor = DataPreprocessor()
    preprocessor.load_preprocessor(PREPROCESSOR_PATH)
    
    # Load data
    print("\n2. Loading and preprocessing data...")
    train_df, _ = preprocessor.load_data(TRAIN_DATA_PATH)
    train_processed = preprocessor.preprocess(train_df, is_train=False, scale=True)
    
    # Split data
    print("\n3. Splitting data...")
    X_train, X_val, y_train, y_val = preprocessor.prepare_train_test_split(
        train_processed,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )
    
    # Load model
    print("\n4. Loading best model...")
    model = joblib.load(BEST_MODEL_PATH)
    print(f"Model loaded: {type(model).__name__}")
    
    # Evaluate
    print("\n5. Evaluating model...")
    evaluator = ModelEvaluator(model, preprocessor)
    
    # Generate report
    metrics = evaluator.generate_report(X_val, y_val, output_dir='reports')
    
    print("\n✓ Evaluation completed successfully!")


if __name__ == '__main__':
    main()
