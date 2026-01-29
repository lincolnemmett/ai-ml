"""
WGU D683 Capstone Task 2 - Data Preprocessing Module
Airbnb Price Prediction for Columbus, Ohio

This module handles data cleaning, imputation, and feature engineering
for the Airbnb listings dataset (Rubric B1).
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os
import re
import ast
from collections import Counter


def load_data(filepath: str) -> pd.DataFrame:
    """Load the Airbnb listings dataset."""
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} listings with {len(df.columns)} columns")
    return df


def remove_inactive_listings(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove inactive listings (no reviews in the last 12 months).
    Uses 'number_of_reviews_ltm' column (reviews in last twelve months).
    """
    initial_count = len(df)
    df = df[df['number_of_reviews_ltm'] > 0].copy()
    removed = initial_count - len(df)
    print(f"Removed {removed} inactive listings (no reviews in 12 months)")
    print(f"Remaining listings: {len(df)}")
    return df


def clean_price_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and convert the price column to numeric.
    Removes listings with missing or invalid prices.
    """
    initial_count = len(df)
    
    # Remove rows with missing prices
    df = df.dropna(subset=['price']).copy()
    
    # Remove $ and , from price strings like "$128.00"
    df['price'] = df['price'].astype(str).str.replace('$', '', regex=False)
    df['price'] = df['price'].str.replace(',', '', regex=False)
    
    # Convert to numeric
    df['price'] = pd.to_numeric(df['price'], errors='coerce')
    
    # Remove any remaining NaN values after conversion
    df = df.dropna(subset=['price'])
    
    # Remove zero or negative prices
    df = df[df['price'] > 0]
    
    removed = initial_count - len(df)
    print(f"Removed {removed} listings with invalid prices")
    print(f"Price range: ${df['price'].min():.2f} - ${df['price'].max():.2f}")
    return df


def remove_price_outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove price outliers using the IQR (Interquartile Range) method.
    Outliers are defined as values below Q1 - 1.5*IQR or above Q3 + 1.5*IQR.
    """
    initial_count = len(df)
    
    Q1 = df['price'].quantile(0.25)
    Q3 = df['price'].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    df = df[(df['price'] >= lower_bound) & (df['price'] <= upper_bound)].copy()
    
    removed = initial_count - len(df)
    print(f"IQR Outlier Removal: Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f}")
    print(f"Price bounds: ${max(0, lower_bound):.2f} - ${upper_bound:.2f}")
    print(f"Removed {removed} price outliers")
    print(f"Remaining listings: {len(df)}")
    return df


def parse_bathrooms_text(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract numeric values from the bathrooms_text column using regex.
    Examples: "2 baths" -> 2.0, "1.5 shared baths" -> 1.5, "Half-bath" -> 0.5
    """
    if 'bathrooms_text' not in df.columns:
        print("No bathrooms_text column found - skipping")
        return df
    
    def extract_bathroom_count(text):
        if pd.isna(text):
            return np.nan
        text = str(text).lower()
        
        # Handle "half-bath" case
        if 'half' in text and not any(c.isdigit() for c in text):
            return 0.5
        
        # Extract numeric value (handles decimals like 1.5)
        match = re.search(r'(\d+\.?\d*)', text)
        if match:
            return float(match.group(1))
        return np.nan
    
    df['bathrooms'] = df['bathrooms_text'].apply(extract_bathroom_count)
    
    # Count how many were parsed
    parsed_count = df['bathrooms'].notna().sum()
    print(f"Parsed {parsed_count} bathroom values from bathrooms_text")
    
    return df


def parse_amenities(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """
    Parse the amenities column (JSON string format) and create binary columns
    for the top N most common amenities.
    """
    if 'amenities' not in df.columns:
        print("No amenities column found - skipping")
        return df
    
    print(f"Parsing amenities column...")
    
    def parse_amenity_list(amenity_str):
        """Parse the amenity string into a list."""
        if pd.isna(amenity_str):
            return []
        try:
            # Handle the format: ["item1", "item2", ...]
            amenities = ast.literal_eval(amenity_str)
            if isinstance(amenities, list):
                return [a.strip().lower() for a in amenities]
        except (ValueError, SyntaxError):
            pass
        return []
    
    # Parse all amenities
    df['amenities_parsed'] = df['amenities'].apply(parse_amenity_list)
    
    # Count all amenities to find most common
    all_amenities = []
    for amenity_list in df['amenities_parsed']:
        all_amenities.extend(amenity_list)
    
    amenity_counts = Counter(all_amenities)
    top_amenities = [amenity for amenity, count in amenity_counts.most_common(top_n)]
    
    print(f"Top {top_n} amenities:")
    for i, (amenity, count) in enumerate(amenity_counts.most_common(top_n), 1):
        print(f"  {i:2d}. {amenity}: {count} listings")
    
    # Create binary columns for top amenities
    for amenity in top_amenities:
        # Clean column name (remove special chars, limit length)
        col_name = 'amenity_' + re.sub(r'[^a-z0-9]', '_', amenity)[:30]
        df[col_name] = df['amenities_parsed'].apply(lambda x: 1 if amenity in x else 0)
    
    # Drop the parsed list column
    df = df.drop(columns=['amenities_parsed'])
    
    print(f"Created {top_n} binary amenity columns")
    return df


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing bedroom and bathroom values using neighborhood medians.
    """
    columns_to_impute = []
    
    if 'bedrooms' in df.columns:
        columns_to_impute.append('bedrooms')
    if 'bathrooms' in df.columns:
        columns_to_impute.append('bathrooms')
    
    if not columns_to_impute:
        print("No bedroom/bathroom columns found - skipping imputation")
        return df
    
    neighbourhood_col = 'neighbourhood_cleansed' if 'neighbourhood_cleansed' in df.columns else 'neighbourhood'
    
    for col in columns_to_impute:
        missing_count = df[col].isna().sum()
        if missing_count > 0:
            # Impute with neighborhood median
            df[col] = df.groupby(neighbourhood_col)[col].transform(
                lambda x: x.fillna(x.median())
            )
            # If still missing (neighborhood has no data), use global median
            df[col] = df[col].fillna(df[col].median())
            print(f"Imputed {missing_count} missing values in '{col}' with neighborhood medians")
    
    return df


def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-Hot Encode categorical features: room_type and neighbourhood.
    """
    # Use neighbourhood_cleansed if available (detailed dataset)
    neighbourhood_col = 'neighbourhood_cleansed' if 'neighbourhood_cleansed' in df.columns else 'neighbourhood'
    
    categorical_cols = ['room_type']
    if neighbourhood_col in df.columns:
        categorical_cols.append(neighbourhood_col)
    
    existing_cats = [col for col in categorical_cols if col in df.columns]
    
    if not existing_cats:
        print("No categorical columns found for encoding")
        return df
    
    print(f"One-Hot Encoding: {existing_cats}")
    for col in existing_cats:
        print(f"  - {col}: {df[col].nunique()} unique values")
    
    df = pd.get_dummies(df, columns=existing_cats, drop_first=True)
    return df


def select_features(df: pd.DataFrame) -> tuple:
    """
    Select numerical features for the model and separate target variable.
    Returns (features_df, target_series, feature_names).
    """
    # Base numerical features
    numerical_features = [
        'latitude', 'longitude', 'minimum_nights', 
        'number_of_reviews', 'availability_365', 'reviews_per_month',
        'calculated_host_listings_count', 'accommodates', 'bedrooms', 'bathrooms', 'beds',
        'review_scores_rating', 'review_scores_cleanliness', 'review_scores_location',
        'review_scores_value'
    ]
    
    # Filter to only existing columns
    numerical_features = [f for f in numerical_features if f in df.columns]
    
    # Get all one-hot encoded columns
    encoded_cols = [col for col in df.columns 
                   if col.startswith('room_type_') or col.startswith('neighbourhood_cleansed_')
                   or col.startswith('neighbourhood_')]
    
    # Get all amenity binary columns
    amenity_cols = [col for col in df.columns if col.startswith('amenity_')]
    
    all_features = numerical_features + encoded_cols + amenity_cols
    
    print(f"Selected {len(numerical_features)} numerical features")
    print(f"Selected {len(encoded_cols)} encoded categorical features")
    print(f"Selected {len(amenity_cols)} amenity features")
    print(f"Total features: {len(all_features)}")
    
    # Handle missing values in features
    features_df = df[all_features].copy()
    features_df = features_df.fillna(features_df.median())
    
    target = df['price'].copy()
    
    return features_df, target, all_features


def scale_features(df: pd.DataFrame, feature_names: list) -> tuple:
    """
    Apply StandardScaler to numerical features (Rubric B1 requirement).
    Returns (scaled_df, scaler).
    """
    # Identify numerical columns (not one-hot encoded or binary amenities)
    numerical_cols = [col for col in feature_names 
                     if not col.startswith('room_type_') 
                     and not col.startswith('neighbourhood_')
                     and not col.startswith('amenity_')]
    
    scaler = StandardScaler()
    
    scaled_df = df.copy()
    if numerical_cols:
        scaled_df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
        print(f"Applied StandardScaler to {len(numerical_cols)} numerical features")
    
    return scaled_df, scaler


def drop_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop original text columns after feature extraction.
    """
    text_cols_to_drop = [
        'amenities', 'bathrooms_text', 'description', 'neighborhood_overview',
        'host_about', 'name', 'listing_url', 'picture_url', 'host_url',
        'host_thumbnail_url', 'host_picture_url', 'host_verifications',
        'host_location', 'host_neighbourhood', 'neighbourhood', 'property_type',
        'license', 'host_name', 'source', 'calendar_updated', 'first_review',
        'last_review', 'host_since', 'last_scraped', 'calendar_last_scraped'
    ]
    
    existing_text_cols = [col for col in text_cols_to_drop if col in df.columns]
    
    if existing_text_cols:
        df = df.drop(columns=existing_text_cols)
        print(f"Dropped {len(existing_text_cols)} text/metadata columns")
    
    return df


def save_clean_data(features: pd.DataFrame, target: pd.Series, output_path: str):
    """Save the cleaned and processed data to CSV."""
    # Combine features and target
    output_df = features.copy()
    output_df['price'] = target.values
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    output_df.to_csv(output_path, index=False)
    print(f"Saved clean data to {output_path}")
    print(f"Final dataset: {len(output_df)} rows, {len(output_df.columns)} columns")


def main():
    """Main preprocessing pipeline."""
    print("=" * 60)
    print("WGU D683 - Airbnb Price Prediction: Data Preprocessing")
    print("=" * 60)
    
    # Paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_path = os.path.join(base_dir, 'listings.csv')
    output_path = os.path.join(base_dir, 'data', 'clean_data.csv')
    
    # Pipeline Steps
    print("\n[Step 1] Loading Data")
    df = load_data(input_path)
    
    print("\n[Step 2] Removing Inactive Listings")
    df = remove_inactive_listings(df)
    
    print("\n[Step 3] Cleaning Price Column")
    df = clean_price_column(df)
    
    print("\n[Step 4] Removing Price Outliers (IQR Method)")
    df = remove_price_outliers_iqr(df)
    
    print("\n[Step 5] Parsing Bathrooms Text")
    df = parse_bathrooms_text(df)
    
    print("\n[Step 6] Parsing Amenities (Top 15)")
    df = parse_amenities(df, top_n=15)
    
    print("\n[Step 7] Imputing Missing Values")
    df = impute_missing_values(df)
    
    print("\n[Step 8] Dropping Text Columns")
    df = drop_text_columns(df)
    
    print("\n[Step 9] Encoding Categorical Features")
    df = encode_categorical_features(df)
    
    print("\n[Step 10] Selecting Features")
    features, target, feature_names = select_features(df)
    
    print("\n[Step 11] Scaling Features (StandardScaler)")
    features_scaled, scaler = scale_features(features, feature_names)
    
    print("\n[Step 12] Saving Clean Data")
    save_clean_data(features_scaled, target, output_path)
    
    print("\n" + "=" * 60)
    print("Preprocessing Complete!")
    print("=" * 60)
    
    return features_scaled, target


if __name__ == "__main__":
    main()
