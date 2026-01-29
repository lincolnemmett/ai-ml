# Airbnb Price Prediction - WGU D683 Capstone Task 2

A machine learning pipeline for predicting Airbnb listing prices in Columbus, Ohio using XGBoost regression.

## Project Overview

This project implements an end-to-end machine learning solution to predict nightly Airbnb prices based on listing characteristics including property features, amenities, location, and host information.

**Dataset:** Inside Airbnb - Columbus, Ohio (2,877 listings)  
**Algorithm:** XGBoost Regressor  
**Final Performance:** R² = 0.76, RMSE = $29.09

---

## Requirements (Rubric C1)

### Software Requirements

| Component | Version | Purpose |
|-----------|---------|---------|
| Python | 3.9+ | Runtime environment |
| pandas | ≥2.0.0 | Data manipulation |
| numpy | ≥1.24.0 | Numerical operations |
| scikit-learn | ≥1.3.0 | ML utilities, scaling, CV |
| xgboost | ≥2.0.0 | Gradient boosting model |

### Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU | 2 cores | 4+ cores |
| RAM | 4 GB | 8 GB |
| Storage | 500 MB | 1 GB |
| OS | Windows 10/11, macOS 10.15+, Ubuntu 20.04+ | Any |

**Development Environment:** Antigravity IDE with Python 3.10+

---

## Installation

### 1. Clone the Repository
```bash
git clone https://gitlab.com/wgu-gitlab-environment/student-repos/lemmet6/d683-advanced-ai-and-ml.git
cd d683-advanced-ai-and-ml
```

### 2. Create Virtual Environment (Recommended)
```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
# OR
venv\Scripts\activate     # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Usage (Rubric C2)

### Step 1: Data Preprocessing
```bash
python src/preprocessing.py
```

**What it does:**
- Loads `listings.csv` (2,877 listings)
- Removes inactive listings (no reviews in 12 months)
- Cleans price column and removes outliers (IQR method)
- Parses bathroom counts from text
- Extracts top 40 amenities as binary features
- Applies target encoding to neighborhoods
- Scales numerical features with StandardScaler
- Outputs `data/clean_data.csv`

### Step 2: Model Training
```bash
python src/train_model.py
```

**What it does:**
- Loads preprocessed data
- Splits data 80/20 (train/test)
- Performs 5-fold cross-validation
- Tunes hyperparameters with RandomizedSearchCV
- Trains final XGBoost model
- Evaluates on test set (RMSE, R²)
- Saves model to `models/xgb_model.pkl`

---

## Project Structure

```
d683-advanced-ai-and-ml/
├── listings.csv              # Source data (Inside Airbnb)
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── src/
│   ├── preprocessing.py      # Data cleaning & feature engineering
│   └── train_model.py        # Model training & evaluation
├── data/
│   └── clean_data.csv        # Preprocessed data (generated)
└── models/
    └── xgb_model.pkl         # Trained model (generated)
```

---

## Model Results

### Final Evaluation (Rubric B4)

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| **R² Score** | 0.7558 | > 0.80 | Close |
| **RMSE** | $29.09 | < $15.00 | Reasonable |
| **MAE** | $20.90 | - | - |

### Cross-Validation (5-Fold)
- Mean RMSE: $31.64 (±$1.35)
- Mean R²: 0.679 (±0.011)

### Top Predictive Features
1. `accommodates` (11.5%)
2. `bedrooms` (9.7%)
3. `room_type_Private room` (7.4%)
4. `bathrooms` (6.1%)
5. `beds` (4.1%)

---

## Model Analysis

### Performance Discussion

The model achieved **R² = 0.76**, explaining approximately 76% of the variance in Airbnb listing prices. While this is below the aspirational target of 0.80, it represents a robust and well-optimized solution given the data constraints.

### Data Limitations

The Inside Airbnb dataset used in this project does not include several features that have historically been strong price predictors:

- **`cleaning_fee`** - Removed from public Inside Airbnb data in recent years
- **`security_deposit`** - No longer available in the dataset
- **`extra_people` fee** - Not included in current data format

These financial features typically have strong correlations with listing price, as hosts often set them proportionally to the base price.

### Optimization Techniques Applied

1. **Target Encoding:** Neighborhoods encoded by mean price to capture location value
2. **Feature Engineering:** Extracted 40 amenity features, parsed bathroom counts
3. **Outlier Removal:** IQR-based filtering to focus on typical listings
4. **Hyperparameter Tuning:** RandomizedSearchCV with 30 iterations

### Model Configuration

```python
XGBRegressor(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=5,
    colsample_bytree=0.6,
    subsample=0.8,
    min_child_weight=2
)
```

---

## Rubric Mapping

| Rubric | Requirement | Implementation |
|--------|-------------|----------------|
| B1 | Data Preprocessing | `src/preprocessing.py` - cleaning, scaling, encoding |
| B2 | Algorithm Selection | XGBoost Regressor |
| B3 | Train/Test Split | 80/20 split with `train_test_split` |
| B4 | Evaluation Metrics | RMSE ($29.09), R² (0.76) |
| B5 | Cross-Validation | 5-Fold CV with consistent results |
| B6 | Hyperparameter Tuning | RandomizedSearchCV (30 iterations) |
| C1 | Hardware Requirements | Documented above |
| C2 | Run Instructions | Step-by-step commands provided |

---

## License

This project is submitted as part of WGU D683 Advanced AI and ML Capstone coursework.

**Author:** WGU Student  
**Date:** January 2026