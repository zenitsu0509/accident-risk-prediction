"""
Prediction Script
Generate predictions for test data using the best trained model
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from preprocessing import DataPreprocessor
from config import *


class Predictor:
    """
    Generate predictions using trained model
    """
    
    def __init__(self, model_path=BEST_MODEL_PATH, preprocessor_path=PREPROCESSOR_PATH):
        """
        Initialize predictor
        
        Args:
            model_path: Path to saved model
            preprocessor_path: Path to saved preprocessor
        """
        print("Loading model and preprocessor...")
        self.model = joblib.load(model_path)
        print(f"✓ Model loaded: {type(self.model).__name__}")
        
        self.preprocessor = DataPreprocessor()
        self.preprocessor.load_preprocessor(preprocessor_path)
        print(f"✓ Preprocessor loaded")
        
    def predict(self, X):
        """
        Make predictions
        
        Args:
            X: Feature matrix
            
        Returns:
            Predictions array
        """
        predictions = self.model.predict(X)
        return predictions
    
    def predict_test_data(self, test_path=TEST_DATA_PATH, output_path='submission.csv'):
        """
        Generate predictions for test data and create submission file
        
        Args:
            test_path: Path to test data
            output_path: Path to save submission file
        """
        print("\n" + "="*60)
        print("GENERATING PREDICTIONS FOR TEST DATA")
        print("="*60)
        
        # Load test data
        print(f"\n1. Loading test data from {test_path}...")
        test_df = pd.read_csv(test_path)
        print(f"   Test data shape: {test_df.shape}")
        
        # Keep IDs
        test_ids = test_df['id'].values
        
        # Preprocess
        print("\n2. Preprocessing test data...")
        test_processed = self.preprocessor.preprocess(test_df, is_train=False, scale=True)
        
        # Remove ID column for prediction
        X_test = test_processed.drop('id', axis=1)
        print(f"   Features shape: {X_test.shape}")
        
        # Make predictions
        print("\n3. Making predictions...")
        predictions = self.predict(X_test)
        print(f"   Predictions generated: {len(predictions)}")
        print(f"   Prediction range: [{predictions.min():.6f}, {predictions.max():.6f}]")
        print(f"   Mean prediction: {predictions.mean():.6f}")
        
        # Create submission dataframe
        submission_df = pd.DataFrame({
            'id': test_ids,
            'accident_risk': predictions
        })
        
        # Save submission
        print(f"\n4. Saving submission to {output_path}...")
        submission_df.to_csv(output_path, index=False)
        print(f"   ✓ Submission file created with {len(submission_df)} predictions")
        
        # Show sample predictions
        print("\n5. Sample predictions:")
        print(submission_df.head(10))
        
        print("\n" + "="*60)
        print("PREDICTION COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        return submission_df
    
    def predict_single(self, features_dict):
        """
        Make prediction for a single instance
        
        Args:
            features_dict: Dictionary of feature values
            
        Returns:
            Prediction value
        """
        # Convert to dataframe
        df = pd.DataFrame([features_dict])
        
        # Add dummy id
        df['id'] = 0
        
        # Preprocess
        df_processed = self.preprocessor.preprocess(df, is_train=False, scale=True)
        X = df_processed.drop('id', axis=1)
        
        # Predict
        prediction = self.predict(X)[0]
        
        return prediction


def main():
    """Main prediction pipeline"""
    print("="*80)
    print("ACCIDENT RISK PREDICTION - INFERENCE")
    print("="*80)
    
    # Initialize predictor
    predictor = Predictor()
    
    # Generate predictions for test data
    submission = predictor.predict_test_data(
        test_path=TEST_DATA_PATH,
        output_path='submission.csv'
    )
    
    # Example single prediction
    print("\n" + "="*60)
    print("EXAMPLE: Single Instance Prediction")
    print("="*60)
    
    example_features = {
        'road_type': 'highway',
        'num_lanes': 3,
        'curvature': 0.8,
        'speed_limit': 70,
        'lighting': 'night',
        'weather': 'foggy',
        'road_signs_present': False,
        'public_road': True,
        'time_of_day': 'evening',
        'holiday': False,
        'school_season': True,
        'num_reported_accidents': 2
    }
    
    print("\nInput features:")
    for key, value in example_features.items():
        print(f"  {key}: {value}")
    
    prediction = predictor.predict_single(example_features)
    print(f"\nPredicted accident risk: {prediction:.6f}")
    
    # Risk interpretation
    if prediction < 0.2:
        risk_level = "LOW"
    elif prediction < 0.5:
        risk_level = "MODERATE"
    elif prediction < 0.7:
        risk_level = "HIGH"
    else:
        risk_level = "VERY HIGH"
    
    print(f"Risk level: {risk_level}")


if __name__ == '__main__':
    main()
