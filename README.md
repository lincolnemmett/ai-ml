# WGU D683 Capstone Task 2: Airbnb Price Prediction

A machine learning model to predict Airbnb listing prices in Columbus, Ohio using XGBoost regression.

## Project Overview

This project implements a price prediction pipeline for Airbnb listings:
- **Data Source**: Inside Airbnb Columbus, Ohio listings dataset
- **Algorithm**: XGBoost Regressor
- **Objective**: Predict nightly listing prices based on location, reviews, and property features

## Hardware Requirements (Rubric C1)

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU | 2 cores | 4+ cores |
| RAM | 4 GB | 8 GB |
| Storage | 500 MB | 1 GB |
| Python | 3.9+ | 3.10+ |

**Operating System**: Windows 10/11, macOS 10.15+, or Ubuntu 20.04+

## Installation (Rubric C2)

### 1. Clone the Repository
```bash
git clone <repository-url>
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

## Running the Pipeline

### Step 1: Data Preprocessing
Run the preprocessing script to clean and prepare the data:
```bash
python src/preprocessing.py
```

**Expected Output**:
- Removes inactive listings (no reviews in 12 months)
- Removes price outliers using IQR method
- Applies StandardScaler to numerical features
- Creates `data/clean_data.csv`

### Step 2: Model Training
Run the training script to train and evaluate the model:
```bash
python src/train_model.py
```

**Expected Output**:
- Performs 5-fold cross-validation
- Tunes hyperparameters via GridSearchCV
- Reports RMSE and R² scores
- Saves model to `models/xgb_model.pkl`

## Project Structure

```
d683-advanced-ai-and-ml/
├── listings.csv              # Source data
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── src/
│   ├── preprocessing.py      # Data cleaning & feature engineering
│   └── train_model.py        # Model training & evaluation
├── data/
│   └── clean_data.csv        # Processed data (generated)
└── models/
    └── xgb_model.pkl         # Trained model (generated)
```

## Rubric Mapping

| Rubric | Requirement | Implementation |
|--------|-------------|----------------|
| B1 | Data Preprocessing | `src/preprocessing.py` |
| B2 | Algorithm Selection | XGBoost in `src/train_model.py` |
| B3 | Training Split | 80/20 split in `train_model.py` |
| B4 | Evaluation Metrics | RMSE & R² in `train_model.py` |
| B5 | Cross-Validation | K=5 fold CV in `train_model.py` |
| B6 | Hyperparameter Tuning | GridSearchCV in `train_model.py` |
| C1 | Hardware Requirements | See above |
| C2 | Run Instructions | See above |

## Target Metrics

- **RMSE**: Target < $15.00
- **R² Score**: Target > 0.80

## License

This project is submitted as part of WGU D683 Advanced AI and ML coursework.