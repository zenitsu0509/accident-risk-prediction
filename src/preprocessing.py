"""
Data Preprocessing Module
Handles data loading, cleaning, and feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
from pathlib import Path


class DataPreprocessor:
    """
    Data preprocessing pipeline for accident risk prediction
    """
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.categorical_cols = [
            'road_type', 'lighting', 'weather', 'road_signs_present',
            'public_road', 'time_of_day', 'holiday', 'school_season'
        ]
        self.numerical_cols = [
            'num_lanes', 'curvature', 'speed_limit', 'num_reported_accidents'
        ]
        
    def load_data(self, train_path, test_path=None):
        """Load training and test datasets"""
        print("Loading data...")
        train_df = pd.read_csv(train_path)
        print(f"Training data loaded: {train_df.shape}")
        
        if test_path:
            test_df = pd.read_csv(test_path)
            print(f"Test data loaded: {test_df.shape}")
            return train_df, test_df
        
        return train_df, None
    
    def engineer_features(self, df, is_train=True):
        """Create new features from existing ones"""
        df = df.copy()
        
        # Interaction features
        df['weather_lighting_risk'] = (
            (df['weather'] == 'foggy').astype(int) * 
            (df['lighting'] == 'night').astype(int)
        )
        
        df['high_curvature_high_speed'] = (
            (df['curvature'] > 0.5).astype(int) * 
            (df['speed_limit'] > 50).astype(int)
        )
        
        # Road complexity score
        df['road_complexity'] = (
            df['curvature'] * 2 + 
            (df['num_lanes'] / 4) + 
            (df['speed_limit'] / 70)
        )
        
        # Risk factors count
        df['risk_factors'] = (
            (df['weather'] == 'foggy').astype(int) +
            (df['weather'] == 'rainy').astype(int) +
            (df['lighting'] == 'night').astype(int) +
            (df['lighting'] == 'dim').astype(int) +
            (df['road_signs_present'] == False).astype(int) +
            (df['curvature'] > 0.7).astype(int)
        )
        
        # Curvature categories
        df['curvature_category'] = pd.cut(
            df['curvature'], 
            bins=[0, 0.3, 0.6, 1.0],
            labels=['low', 'medium', 'high']
        )
        
        # Speed limit categories
        df['speed_category'] = pd.cut(
            df['speed_limit'],
            bins=[0, 35, 50, 100],
            labels=['low', 'medium', 'high']
        )
        
        return df
    
    def encode_categorical(self, df, is_train=True):
        """Encode categorical variables"""
        df = df.copy()
        
        # Convert string columns to categorical
        for col in self.categorical_cols:
            if col in df.columns:
                if is_train:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
                else:
                    if col in self.label_encoders:
                        df[col] = self.label_encoders[col].transform(df[col].astype(str))
        
        # Encode new categorical features if they exist
        new_cat_cols = ['curvature_category', 'speed_category']
        for col in new_cat_cols:
            if col in df.columns:
                if is_train:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
                else:
                    if col in self.label_encoders:
                        df[col] = self.label_encoders[col].transform(df[col].astype(str))
        
        return df
    
    def scale_features(self, df, is_train=True):
        """Scale numerical features"""
        df = df.copy()
        
        # Features to scale (excluding target and id)
        scale_cols = [col for col in df.columns 
                     if col not in ['id', 'accident_risk']]
        
        if is_train:
            df[scale_cols] = self.scaler.fit_transform(df[scale_cols])
        else:
            df[scale_cols] = self.scaler.transform(df[scale_cols])
        
        return df
    
    def preprocess(self, df, is_train=True, scale=True):
        """
        Full preprocessing pipeline
        
        Args:
            df: Input dataframe
            is_train: Whether this is training data
            scale: Whether to scale features
            
        Returns:
            Preprocessed dataframe
        """
        # Engineer features
        df = self.engineer_features(df, is_train)
        
        # Encode categorical
        df = self.encode_categorical(df, is_train)
        
        # Scale if requested
        if scale:
            df = self.scale_features(df, is_train)
        
        return df
    
    def prepare_train_test_split(self, df, test_size=0.2, random_state=42):
        """
        Split data into train and validation sets
        
        Args:
            df: Input dataframe with target column
            test_size: Fraction of data for validation
            random_state: Random seed
            
        Returns:
            X_train, X_val, y_train, y_val
        """
        # Separate features and target
        X = df.drop(['id', 'accident_risk'], axis=1)
        y = df['accident_risk']
        
        # Split
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        print(f"Training set: {X_train.shape}")
        print(f"Validation set: {X_val.shape}")
        
        return X_train, X_val, y_train, y_val
    
    def save_preprocessor(self, filepath):
        """Save the preprocessor objects"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        preprocessor_state = {
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
            'categorical_cols': self.categorical_cols,
            'numerical_cols': self.numerical_cols
        }
        
        joblib.dump(preprocessor_state, filepath)
        print(f"Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath):
        """Load the preprocessor objects"""
        preprocessor_state = joblib.load(filepath)
        
        self.label_encoders = preprocessor_state['label_encoders']
        self.scaler = preprocessor_state['scaler']
        self.categorical_cols = preprocessor_state['categorical_cols']
        self.numerical_cols = preprocessor_state['numerical_cols']
        
        print(f"Preprocessor loaded from {filepath}")


def main():
    """Example usage"""
    from pathlib import Path
    
    # Setup paths
    base_dir = Path(__file__).parent.parent
    train_path = base_dir / 'data' / 'train.csv'
    test_path = base_dir / 'data' / 'test.csv'
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Load data
    train_df, test_df = preprocessor.load_data(train_path, test_path)
    
    # Preprocess training data
    print("\nPreprocessing training data...")
    train_processed = preprocessor.preprocess(train_df, is_train=True, scale=True)
    
    # Preprocess test data
    print("\nPreprocessing test data...")
    test_processed = preprocessor.preprocess(test_df, is_train=False, scale=True)
    
    print(f"\nProcessed training data shape: {train_processed.shape}")
    print(f"Processed test data shape: {test_processed.shape}")
    
    # Save preprocessor
    preprocessor_path = base_dir / 'models' / 'preprocessor.pkl'
    preprocessor.save_preprocessor(preprocessor_path)
    
    print("\nFeatures after preprocessing:")
    print(train_processed.columns.tolist())


if __name__ == '__main__':
    main()
