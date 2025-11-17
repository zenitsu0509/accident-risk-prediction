# Accident Risk Prediction - MLOps Project

A complete machine learning operations (MLOps) project for predicting road accident risk using MLflow for experiment tracking and model management.

## 📋 Project Overview

This project predicts accident risk based on various road and environmental features including:
- Road characteristics (type, lanes, curvature, speed limit)
- Environmental conditions (weather, lighting)
- Temporal factors (time of day, holidays, school season)
- Historical data (number of reported accidents)

## 🏗️ Project Structure

```
ml-oops/
├── data/
│   ├── train.csv              # Training dataset
│   ├── test.csv               # Test dataset
│   └── sample_submission.csv  # Submission template
├── notebooks/
│   └── 01_eda.ipynb          # Exploratory Data Analysis
├── src/
│   ├── config.py             # Project configuration
│   ├── preprocessing.py      # Data preprocessing pipeline
│   ├── train.py              # Model training with MLflow
│   ├── evaluate.py           # Model evaluation
│   └── predict.py            # Prediction script
├── models/
│   ├── preprocessor.pkl      # Saved preprocessor
│   └── best_model.pkl        # Best trained model
├── mlruns/                    # MLflow experiment tracking
├── reports/                   # Evaluation reports and plots
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository (if applicable)
git clone <repository-url>
cd ml-oops

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Exploratory Data Analysis

```bash
# Open Jupyter notebook
jupyter notebook notebooks/01_eda.ipynb
```

### 3. Train Models with MLflow

```bash
# Train multiple models and track with MLflow
python src/train.py
```

This will:
- Preprocess the data with feature engineering
- Train 6 different models (Random Forest, XGBoost, LightGBM, etc.)
- Track all experiments in MLflow
- Save the best model automatically

### 4. View MLflow UI

```bash
# Launch MLflow UI to compare experiments
mlflow ui
```

Then open http://localhost:5000 in your browser to:
- Compare model performance
- View metrics and parameters
- Analyze experiment runs

### 5. Evaluate Best Model

```bash
# Generate evaluation report with visualizations
python src/evaluate.py
```

This creates detailed plots in `reports/`:
- Predictions vs Actual values
- Residual analysis
- Error distribution
- Feature importance

### 6. Make Predictions

```bash
# Generate predictions for test data
python src/predict.py
```

This creates `submission.csv` with predictions for the test set.

## 📊 Features

### Data Preprocessing
- **Feature Engineering**: 
  - Interaction features (weather × lighting, curvature × speed)
  - Road complexity score
  - Risk factors aggregation
  - Categorical binning
- **Encoding**: Label encoding for categorical variables
- **Scaling**: StandardScaler for numerical features

### Models Trained
1. **Random Forest Regressor**
2. **XGBoost Regressor**
3. **LightGBM Regressor**
4. **Gradient Boosting Regressor**
5. **Ridge Regression**
6. **Lasso Regression**

### MLflow Tracking
- All hyperparameters logged
- Training and validation metrics tracked
- Cross-validation scores recorded
- Models versioned and saved
- Easy comparison across experiments

### Evaluation Metrics
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **R²** (R-squared Score)
- **MAPE** (Mean Absolute Percentage Error)

## 📈 Model Performance

The best model is automatically selected based on validation RMSE. View detailed comparisons in the MLflow UI.

## 🔧 Configuration

Edit `src/config.py` to customize:
- Data paths
- MLflow settings
- Model hyperparameters
- Training parameters
- Evaluation metrics

## 📝 Usage Examples

### Training Custom Model

```python
from src.train import ModelTrainer
from src.preprocessing import DataPreprocessor

# Initialize
preprocessor = DataPreprocessor()
trainer = ModelTrainer(experiment_name="my_experiment")

# Load and preprocess data
train_df, _ = preprocessor.load_data('data/train.csv')
train_processed = preprocessor.preprocess(train_df, is_train=True)

# Split and train
X_train, X_val, y_train, y_val = preprocessor.prepare_train_test_split(train_processed)
results = trainer.train_all_models(X_train, y_train, X_val, y_val)
```

### Making Single Prediction

```python
from src.predict import Predictor

# Initialize predictor
predictor = Predictor()

# Define features
features = {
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

# Get prediction
risk = predictor.predict_single(features)
print(f"Predicted accident risk: {risk:.4f}")
```

## 📚 Key Insights from EDA

- **Dataset**: 517,756 training samples, 172,587 test samples
- **Target Range**: 0.0 to 1.0 (continuous regression)
- **Top Correlated Features**: Curvature, weather conditions, lighting
- **No Missing Values**: Complete dataset
- **Feature Types**: 8 categorical, 4 numerical features

## 🛠️ Technologies Used

- **Python 3.8+**
- **MLflow**: Experiment tracking and model registry
- **scikit-learn**: ML algorithms and preprocessing
- **XGBoost & LightGBM**: Gradient boosting frameworks
- **Pandas & NumPy**: Data manipulation
- **Matplotlib & Seaborn**: Visualization
- **Jupyter**: Interactive analysis

## 📊 MLflow Features Used

1. **Experiment Tracking**: All training runs tracked
2. **Metric Logging**: Train/val/CV metrics
3. **Parameter Logging**: All hyperparameters
4. **Model Registry**: Best models saved
5. **Artifacts**: Models and preprocessors stored
6. **UI Dashboard**: Interactive comparison

## 🎯 Best Practices Implemented

- ✅ Modular code structure
- ✅ Configuration management
- ✅ Experiment tracking with MLflow
- ✅ Automated model selection
- ✅ Comprehensive evaluation
- ✅ Feature engineering pipeline
- ✅ Version control for models
- ✅ Documentation

## 📖 Next Steps

To extend this project:
1. **Hyperparameter Tuning**: Use MLflow with GridSearchCV/RandomizedSearchCV
2. **Feature Selection**: Add automated feature selection
3. **Ensemble Methods**: Combine multiple models
4. **API Deployment**: Create REST API for predictions
5. **Docker**: Containerize the application
6. **CI/CD**: Add automated testing and deployment
7. **Monitoring**: Track model performance over time

## 🤝 Contributing

Feel free to open issues or submit pull requests for improvements!

## 📄 License

This project is open source and available under the MIT License.

## 👨‍💻 Author

Created as a demonstration of MLOps best practices with MLflow.

---

**Happy Modeling! 🚀**

For questions or issues, please refer to the MLflow documentation: https://mlflow.org/docs/latest/index.html
