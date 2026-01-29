"""
WGU D683 Capstone Task 2 - Model Training Module
Airbnb Price Prediction for Columbus, Ohio

This module handles model training, cross-validation, hyperparameter tuning,
and evaluation (Rubric B2-B6).
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
import pickle
import os
import time


def load_clean_data(filepath: str) -> tuple:
    """
    Load the preprocessed data.
    Returns (X, y) where X is features and y is target (price).
    """
    print(f"Loading preprocessed data from {filepath}...")
    df = pd.read_csv(filepath)
    
    # Separate features and target
    y = df['price']
    X = df.drop(columns=['price'])
    
    print(f"Loaded {len(df)} samples with {len(X.columns)} features")
    return X, y


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42) -> tuple:
    """
    Split data into training and testing sets (80/20 split - Rubric B3).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"Training set: {len(X_train)} samples ({100*(1-test_size):.0f}%)")
    print(f"Testing set: {len(X_test)} samples ({100*test_size:.0f}%)")
    
    return X_train, X_test, y_train, y_test


def initialize_model() -> XGBRegressor:
    """
    Initialize XGBoost Regressor with default parameters (Rubric B2).
    """
    model = XGBRegressor(
        objective='reg:squarederror',
        random_state=42,
        n_jobs=-1
    )
    print("Initialized XGBRegressor with default parameters")
    return model


def perform_cross_validation(model: XGBRegressor, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> dict:
    """
    Perform K-Fold Cross-Validation to validate model stability (Rubric B5).
    Uses k=5 folds as specified in the plan.
    """
    print(f"\nPerforming {cv}-Fold Cross-Validation...")
    
    # Use negative MSE as scoring (sklearn convention)
    cv_scores_mse = cross_val_score(model, X, y, cv=cv, scoring='neg_mean_squared_error')
    cv_scores_r2 = cross_val_score(model, X, y, cv=cv, scoring='r2')
    
    # Convert to RMSE
    cv_rmse = np.sqrt(-cv_scores_mse)
    
    results = {
        'rmse_scores': cv_rmse,
        'rmse_mean': cv_rmse.mean(),
        'rmse_std': cv_rmse.std(),
        'r2_scores': cv_scores_r2,
        'r2_mean': cv_scores_r2.mean(),
        'r2_std': cv_scores_r2.std()
    }
    
    print(f"\nCross-Validation Results ({cv} folds):")
    print("-" * 40)
    print(f"RMSE per fold: {[f'${x:.2f}' for x in cv_rmse]}")
    print(f"RMSE Mean: ${results['rmse_mean']:.2f} (+/- ${results['rmse_std']:.2f})")
    print(f"R² per fold: {[f'{x:.4f}' for x in cv_scores_r2]}")
    print(f"R² Mean: {results['r2_mean']:.4f} (+/- {results['r2_std']:.4f})")
    
    return results


def perform_hyperparameter_tuning(X_train: pd.DataFrame, y_train: pd.Series) -> tuple:
    """
    Hyperparameter tuning using GridSearchCV (Rubric B6).
    Tunes max_depth and learning_rate as specified.
    """
    print("\nPerforming Hyperparameter Tuning with GridSearchCV...")
    
    param_grid = {
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.3],
        'n_estimators': [100, 200]
    }
    
    base_model = XGBRegressor(
        objective='reg:squarederror',
        random_state=42,
        n_jobs=-1
    )
    
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=5,
        scoring='neg_mean_squared_error',
        verbose=1,
        n_jobs=-1
    )
    
    print(f"Parameter grid: {param_grid}")
    print(f"Total combinations: {len(param_grid['max_depth']) * len(param_grid['learning_rate']) * len(param_grid['n_estimators'])}")
    
    start_time = time.time()
    grid_search.fit(X_train, y_train)
    elapsed_time = time.time() - start_time
    
    print(f"\nTuning completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
    print(f"\nBest Parameters:")
    print("-" * 40)
    for param, value in grid_search.best_params_.items():
        print(f"  {param}: {value}")
    
    best_rmse = np.sqrt(-grid_search.best_score_)
    print(f"\nBest CV RMSE: ${best_rmse:.2f}")
    
    return grid_search.best_estimator_, grid_search.best_params_


def train_model(model: XGBRegressor, X_train: pd.DataFrame, y_train: pd.Series) -> XGBRegressor:
    """
    Train the XGBoost model on the training data.
    """
    print("\nTraining model...")
    start_time = time.time()
    
    model.fit(X_train, y_train)
    
    elapsed_time = time.time() - start_time
    print(f"Training completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
    
    if elapsed_time > 300:  # 5 minutes
        print("WARNING: Training exceeded 5-minute constraint!")
    else:
        print("✓ Training completed within 5-minute constraint")
    
    return model


def evaluate_model(model: XGBRegressor, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """
    Evaluate model performance using RMSE and R² Score (Rubric B4).
    """
    print("\nEvaluating Model on Test Set...")
    print("-" * 40)
    
    y_pred = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    results = {
        'rmse': rmse,
        'r2': r2
    }
    
    print(f"\nFinal Model Evaluation (Rubric B4):")
    print("=" * 40)
    print(f"RMSE: ${rmse:.2f}")
    print(f"  Target: < $15.00 | {'✓ MET' if rmse < 15 else '✗ NOT MET'}")
    print(f"\nR² Score: {r2:.4f}")
    print(f"  Target: > 0.80 | {'✓ MET' if r2 > 0.80 else '✗ NOT MET'}")
    print("=" * 40)
    
    return results


def save_model(model: XGBRegressor, filepath: str):
    """Save the trained model to disk."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"\nModel saved to {filepath}")


def main():
    """Main training pipeline."""
    print("=" * 60)
    print("WGU D683 - Airbnb Price Prediction: Model Training")
    print("=" * 60)
    
    # Paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'clean_data.csv')
    model_path = os.path.join(base_dir, 'models', 'xgb_model.pkl')
    
    # Load data
    print("\n[Step 1] Loading Preprocessed Data")
    X, y = load_clean_data(data_path)
    
    # Split data (B3)
    print("\n[Step 2] Splitting Data (80/20)")
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Initialize model (B2)
    print("\n[Step 3] Initializing XGBoost Model")
    model = initialize_model()
    
    # Cross-validation (B5)
    print("\n[Step 4] Cross-Validation (K=5)")
    cv_results = perform_cross_validation(model, X_train, y_train, cv=5)
    
    # Hyperparameter tuning (B6)
    print("\n[Step 5] Hyperparameter Tuning")
    best_model, best_params = perform_hyperparameter_tuning(X_train, y_train)
    
    # Train final model
    print("\n[Step 6] Training Final Model")
    trained_model = train_model(best_model, X_train, y_train)
    
    # Evaluate (B4)
    print("\n[Step 7] Final Evaluation")
    eval_results = evaluate_model(trained_model, X_test, y_test)
    
    # Save model
    print("\n[Step 8] Saving Model")
    save_model(trained_model, model_path)
    
    print("\n" + "=" * 60)
    print("Training Pipeline Complete!")
    print("=" * 60)
    
    return trained_model, eval_results


if __name__ == "__main__":
    main()
