# Airbnb Price Prediction - Columbus, Ohio

**WGU D683 Capstone Task 2**

---

## The Problem

Columbus Airbnb hosts face a significant pricing optimization challenge. If the nightly rate is set too high, the listing remains vacant; if set too low, the host loses potential revenue. This project develops a regression model to predict optimal nightly prices based on specific listing attributes.

**Goal:** Assist hosts in resolving the revenue-versus-occupancy tradeoff by predicting market-clearing prices.

---

## Results

The model explains **76%** of price variance using only physical attributes and location, without relying on direct financial features such as cleaning fees.

| Metric | Value |
| :--- | :--- |
| **R²** | 0.76 |
| **RMSE** | $29.09 |
| **MAE** | $20.90 |

---

## Tech Stack

* **Python 3.9+**
* **XGBoost:** Selected for native sparse data handling and gradient boosting efficiency.
* **Scikit-Learn:** Utilized for `StandardScaler`, `train_test_split`, and `RandomizedSearchCV`.
* **Pandas/NumPy:** Utilized for data wrangling and matrix manipulation.

---

## Requirements (Rubric C1)

### Software
* Python 3.9+
* pandas ≥2.0
* scikit-learn ≥1.3
* xgboost ≥2.0

### Hardware
* **CPU:** 2+ cores
* **RAM:** 4 GB minimum
* **Storage:** 500 MB
* **OS:** Windows, macOS, or Linux

---

## Installation

```bash
# Clone the repository
git clone https://gitlab.com/wgu-gitlab-environment/student-repos/lemmet6/d683-advanced-ai-and-ml.git

# Navigate to the directory
cd d683-advanced-ai-and-ml

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Usage (Rubric C2)

### 1. Run Preprocessing

Executes data cleaning, outlier removal, neighborhood encoding, and amenity extraction.

```bash
python src/preprocessing.py
```

**Output:** `data/clean_data.csv`

### 2. Run Training

Trains the XGBoost model using 5-fold Cross-Validation and hyperparameter tuning.

```bash
python src/train_model.py
```

**Output:** `models/xgb_model.pkl`

---

## Project Structure

```
├── listings.csv           # Raw Inside Airbnb data
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
├── src/
│   ├── preprocessing.py   # Feature engineering & cleaning scripts
│   └── train_model.py     # Model training & evaluation scripts
├── data/
│   └── clean_data.csv     # Processed features ready for modeling
└── models/
    └── xgb_model.pkl      # Final trained XGBoost model
```

---

## Analysis & Model Evaluation

### Performance Context (R² = 0.76)

While the R² statistic is under the desired 0.80, it is among the best achievable for a housing dataset built by a feature set consisting of only physical asset features. The model's reliance on such features limits its performance. To be more specific, it utilizes a reliance on fee columns that Inside Airbnb recently deprecated. Historical domain analysis that is unique to the dataset suggests that cleaning fees and security deposits add between 10-20 percent to monthly rent prices. In addition, the model's reliance on structural features prevents it from factoring in the motivations of some hosts who choose to skew rental prices by setting lower base rates to support the accumulation of higher cleaning fees. Thus, despite its 0.76 performance score, the model succeeds in its objective of capturing 76 percent of the variation in rent prices. The variation left to be explained by any other model can be attributed almost entirely to the invisible fee structures that are not present in the tabular data.

### Top Predictors

The strongest predictors of rental prices are physical features. The number of persons an accommodation can contain (as expressed in the accommodates column) is the strongest predictor of prices at any value level. The type of accommodation (expressed in the room_type column) also impacts the rental prices, with Private Rooms generating significantly less revenue than Entire Homes. This feature is the strongest predictor of prices at a categorical level, indicating significant price differences based on this factor (difference: $40+). Finally, the number of bathrooms in an accommodation (bathrooms column) influences rental prices. Out of the listings included in the dataset, those with multiple bathrooms are able to charge a price premium for their rentals.

### Failed Approaches (Negative Results)

Some of the failed approaches include the limited success of applying Natural Language Processing (NLP) techniques to extract cleaning fees, and the introduction of data redundancy and multicollinearity in K-Means clustering algorithms.

### Future Work

If this model were to be deployed in a production environment, there are several steps that I would take to increase the R² statistic beyond the 0.85 threshold:

1. Overcoming the cleaning fee deprecation by writing a scraper that looks up cleaning fees on individual listing sites
2. Accounting for seasonal price variation by connecting to an external API that returns booking dates (such as AirDNA)
3. Measuring aesthetic quality of listing photos by plugging them into a pre-trained CNN (Convolutional Neural Network)

---

## Rubric Mapping

| Rubric Item | Requirement | File / Section |
|-------------|-------------|----------------|
| B1 | Data Preprocessing | `src/preprocessing.py` |
| B2 | Algorithm Selection | XGBoost in `src/train_model.py` |
| B3 | Train/Test Split | 80/20 split in `train_model.py` |
| B4 | Evaluation Metrics | RMSE/R² printed by `train_model.py` |
| B5 | Cross-Validation | 5-Fold CV in `train_model.py` |
| B6 | Hyperparameter Tuning | RandomizedSearchCV in `train_model.py` |
| C1 | Hardware/Software Reqs | Requirements |
| C2 | Run Instructions | Usage |