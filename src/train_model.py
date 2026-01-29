"""
WGU D683 Capstone Task 2 - Model Training Module
Airbnb Price Prediction for Columbus, Ohio

Clean & Simple training pipeline with XGBoost.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
import pickle
import os
import time


def load_clean_data(filepath: str) -> tuple:
    """Load the preprocessed data."""
    print(f"Loading: {filepath}")
    df = pd.read_csv(filepath)
    
    y = df['price']
    X = df.drop(columns=['price'])
    
    print(f"Samples: {len(df)}, Features: {len(X.columns)}")
    print(f"Price: ${y.min():.2f} - ${y.max():.2f}")
    return X, y


def split_data(X, y, test_size=0.2, random_state=42):
    """Split data 80/20 (Rubric B3)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")
    return X_train, X_test, y_train, y_test


def create_model():
    """Create XGBoost model with robust parameters (Rubric B2)."""
    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        colsample_bytree=0.8,
        subsample=0.8,
        min_child_weight=3,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective='reg:squarederror',
        random_state=42,
        n_jobs=-1
    )
    print("XGBoost: n_estimators=500, lr=0.05, depth=5, colsample=0.8")
    return model


def cross_validate(model, X, y, cv=5):
    """5-Fold Cross-Validation (Rubric B5)."""
    print(f"\n{cv}-Fold Cross-Validation...")
    
    rmse_scores = -cross_val_score(model, X, y, cv=cv, scoring='neg_root_mean_squared_error')
    r2_scores = cross_val_score(model, X, y, cv=cv, scoring='r2')
    
    print(f"RMSE: {[f'${x:.2f}' for x in rmse_scores]}")
    print(f"Mean RMSE: ${rmse_scores.mean():.2f} (+/- ${rmse_scores.std():.2f})")
    print(f"R²: {[f'{x:.4f}' for x in r2_scores]}")
    print(f"Mean R²: {r2_scores.mean():.4f} (+/- {r2_scores.std():.4f})")
    
    return {'rmse_mean': rmse_scores.mean(), 'r2_mean': r2_scores.mean()}


def tune_hyperparameters(X_train, y_train, n_iter=30):
    """Hyperparameter tuning with RandomizedSearchCV (Rubric B6)."""
    print(f"\nHyperparameter Tuning ({n_iter} iterations)...")
    
    param_dist = {
        'n_estimators': [300, 400, 500, 600],
        'max_depth': [3, 4, 5, 6, 7],
        'learning_rate': [0.01, 0.03, 0.05, 0.08],
        'colsample_bytree': [0.6, 0.7, 0.8, 0.9],
        'subsample': [0.6, 0.7, 0.8, 0.9],
        'min_child_weight': [1, 2, 3, 4],
    }
    
    search = RandomizedSearchCV(
        XGBRegressor(objective='reg:squarederror', random_state=42, n_jobs=-1),
        param_dist, n_iter=n_iter, cv=5,
        scoring='neg_root_mean_squared_error',
        random_state=42, n_jobs=-1, verbose=1
    )
    
    start = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - start
    
    print(f"Tuning: {elapsed:.1f}s")
    print(f"Best params: {search.best_params_}")
    print(f"Best CV RMSE: ${-search.best_score_:.2f}")
    
    return search.best_estimator_


def train_model(model, X_train, y_train):
    """Train the model."""
    print("\nTraining...")
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    print(f"Training: {elapsed:.2f}s ✓")
    return model


def evaluate(model, X_test, y_test):
    """Evaluate model (Rubric B4)."""
    y_pred = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mae = np.mean(np.abs(y_test - y_pred))
    
    print("\n" + "=" * 50)
    print("FINAL EVALUATION (Rubric B4)")
    print("=" * 50)
    print(f"RMSE: ${rmse:.2f}  (Target: <$15) {'✓' if rmse < 15 else '✗'}")
    print(f"R²:   {r2:.4f}   (Target: >0.80) {'✓' if r2 > 0.80 else '✗'}")
    print(f"MAE:  ${mae:.2f}")
    print("=" * 50)
    
    # Samples
    print("\nSamples:")
    for i in range(min(5, len(y_test))):
        actual = y_test.iloc[i]
        pred = y_pred[i]
        print(f"  ${actual:.0f} → ${pred:.0f} (err: ${pred-actual:+.0f})")
    
    return {'rmse': rmse, 'r2': r2}


def feature_importance(model, feature_names, top_n=10):
    """Show top features."""
    print(f"\nTop {top_n} Features:")
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    for i, idx in enumerate(indices, 1):
        print(f"  {i}. {feature_names[idx]}: {importances[idx]:.4f}")


def save_model(model, filepath):
    """Save model."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"\nSaved: {filepath}")


def main():
    """Main pipeline."""
    print("=" * 60)
    print("WGU D683 - Airbnb Price Prediction")
    print("=" * 60)
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'clean_data.csv')
    model_path = os.path.join(base_dir, 'models', 'xgb_model.pkl')
    
    # Load
    print("\n[1] Loading Data")
    X, y = load_clean_data(data_path)
    
    # Split (B3)
    print("\n[2] Splitting (80/20)")
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Model (B2)
    print("\n[3] Creating Model")
    model = create_model()
    
    # CV (B5)
    print("\n[4] Cross-Validation")
    cv_results = cross_validate(model, X_train, y_train)
    
    # Tune (B6)
    print("\n[5] Hyperparameter Tuning")
    best_model = tune_hyperparameters(X_train, y_train, n_iter=30)
    
    # Train
    print("\n[6] Training")
    trained_model = train_model(best_model, X_train, y_train)
    
    # Evaluate (B4)
    print("\n[7] Evaluation")
    results = evaluate(trained_model, X_test, y_test)
    
    # Features
    print("\n[8] Feature Importance")
    feature_importance(trained_model, list(X.columns))
    
    # Save
    print("\n[9] Saving")
    save_model(trained_model, model_path)
    
    print("\n" + "=" * 60)
    print("Complete!")
    print("=" * 60)
    
    return trained_model, results


if __name__ == "__main__":
    main()
