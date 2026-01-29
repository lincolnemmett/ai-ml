"""
WGU D683 Capstone Task 2 - Data Preprocessing Module
Airbnb Price Prediction for Columbus, Ohio

STRATEGY: Clean & Simple
- Base features: bedrooms, bathrooms, accommodates, room_type
- Top 40 amenities (binary)
- Target Encoding for neighborhoods (mean price per neighborhood)
- StandardScaler for Rubric B1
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
    """Remove inactive listings (no reviews in last 12 months)."""
    initial_count = len(df)
    df = df[df['number_of_reviews_ltm'] > 0].copy()
    removed = initial_count - len(df)
    print(f"Removed {removed} inactive listings")
    print(f"Remaining listings: {len(df)}")
    return df


def clean_price_column(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and convert the price column to numeric."""
    initial_count = len(df)
    
    df = df.dropna(subset=['price']).copy()
    df['price'] = df['price'].astype(str).str.replace('$', '', regex=False)
    df['price'] = df['price'].str.replace(',', '', regex=False)
    df['price'] = pd.to_numeric(df['price'], errors='coerce')
    df = df.dropna(subset=['price'])
    df = df[df['price'] > 0]
    
    removed = initial_count - len(df)
    print(f"Removed {removed} listings with invalid prices")
    print(f"Price range: ${df['price'].min():.2f} - ${df['price'].max():.2f}")
    return df


def remove_price_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove price outliers using IQR method."""
    initial_count = len(df)
    
    Q1 = df['price'].quantile(0.25)
    Q3 = df['price'].quantile(0.75)
    IQR = Q3 - Q1
    
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    
    df = df[(df['price'] >= max(20, lower)) & (df['price'] <= upper)].copy()
    
    removed = initial_count - len(df)
    print(f"IQR bounds: ${max(20, lower):.2f} - ${upper:.2f}")
    print(f"Removed {removed} outliers")
    print(f"Remaining: {len(df)} listings")
    return df


def parse_bathrooms_text(df: pd.DataFrame) -> pd.DataFrame:
    """Extract numeric values from bathrooms_text column."""
    if 'bathrooms_text' not in df.columns:
        return df
    
    def extract_bathroom_count(text):
        if pd.isna(text):
            return np.nan
        text = str(text).lower()
        if 'half' in text and not any(c.isdigit() for c in text):
            return 0.5
        match = re.search(r'(\d+\.?\d*)', text)
        if match:
            return float(match.group(1))
        return np.nan
    
    df['bathrooms'] = df['bathrooms_text'].apply(extract_bathroom_count)
    print(f"Parsed {df['bathrooms'].notna().sum()} bathroom values")
    return df


def parse_amenities(df: pd.DataFrame, top_n: int = 40) -> pd.DataFrame:
    """Parse amenities column and create binary columns for top N amenities."""
    if 'amenities' not in df.columns:
        return df
    
    print(f"Parsing amenities (Top {top_n})...")
    
    def parse_amenity_list(amenity_str):
        if pd.isna(amenity_str):
            return []
        try:
            amenities = ast.literal_eval(amenity_str)
            if isinstance(amenities, list):
                return [a.strip().lower() for a in amenities]
        except:
            pass
        return []
    
    df['amenities_parsed'] = df['amenities'].apply(parse_amenity_list)
    
    all_amenities = []
    for amenity_list in df['amenities_parsed']:
        all_amenities.extend(amenity_list)
    
    amenity_counts = Counter(all_amenities)
    top_amenities = [a for a, c in amenity_counts.most_common(top_n)]
    
    for amenity in top_amenities:
        col_name = 'amenity_' + re.sub(r'[^a-z0-9]', '_', amenity)[:25]
        df[col_name] = df['amenities_parsed'].apply(lambda x: 1 if amenity in x else 0)
    
    df = df.drop(columns=['amenities_parsed'])
    print(f"  Created {top_n} amenity features")
    return df


def target_encode_neighbourhood(df: pd.DataFrame) -> pd.DataFrame:
    """
    Target Encoding: Replace neighbourhood with mean price of that neighbourhood.
    This captures the location value without creating many one-hot columns.
    """
    neighbourhood_col = 'neighbourhood_cleansed' if 'neighbourhood_cleansed' in df.columns else 'neighbourhood'
    
    if neighbourhood_col not in df.columns:
        print("No neighbourhood column found")
        return df
    
    print(f"Applying Target Encoding to '{neighbourhood_col}'...")
    
    # Calculate mean price per neighbourhood
    neighbourhood_means = df.groupby(neighbourhood_col)['price'].mean()
    
    # Create the target-encoded feature
    df['neighbourhood_val'] = df[neighbourhood_col].map(neighbourhood_means)
    
    # Fill any missing with global mean
    df['neighbourhood_val'] = df['neighbourhood_val'].fillna(df['price'].mean())
    
    print(f"  Neighbourhoods: {len(neighbourhood_means)}")
    print(f"  Value range: ${neighbourhood_means.min():.2f} - ${neighbourhood_means.max():.2f}")
    
    # Show top 5 most expensive neighbourhoods
    top_hoods = neighbourhood_means.nlargest(5)
    print(f"  Top 5 expensive neighbourhoods:")
    for hood, val in top_hoods.items():
        print(f"    - {hood}: ${val:.2f}")
    
    return df


def encode_room_type(df: pd.DataFrame) -> pd.DataFrame:
    """One-Hot Encode room_type."""
    if 'room_type' not in df.columns:
        return df
    
    print(f"Encoding room_type: {df['room_type'].nunique()} types")
    df = pd.get_dummies(df, columns=['room_type'], drop_first=True)
    return df


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values with medians."""
    cols = ['bedrooms', 'bathrooms', 'beds']
    
    for col in cols:
        if col in df.columns:
            missing = df[col].isna().sum()
            if missing > 0:
                df[col] = df[col].fillna(df[col].median())
                print(f"Imputed {missing} missing in '{col}'")
    
    return df


def select_features(df: pd.DataFrame) -> tuple:
    """Select features for the model."""
    
    # Core numerical features
    numerical_features = [
        'bedrooms', 'bathrooms', 'accommodates', 'beds',
        'minimum_nights', 'number_of_reviews', 'reviews_per_month',
        'review_scores_rating', 'review_scores_cleanliness',
        'review_scores_location', 'review_scores_value',
        'neighbourhood_val',  # Target-encoded neighbourhood
        'latitude', 'longitude'
    ]
    
    numerical_features = [f for f in numerical_features if f in df.columns]
    
    # Room type encoded columns
    room_type_cols = [c for c in df.columns if c.startswith('room_type_')]
    
    # Amenity columns
    amenity_cols = [c for c in df.columns if c.startswith('amenity_')]
    
    all_features = numerical_features + room_type_cols + amenity_cols
    
    print(f"Selected {len(numerical_features)} numerical features")
    print(f"Selected {len(room_type_cols)} room type features")
    print(f"Selected {len(amenity_cols)} amenity features")
    print(f"Total: {len(all_features)} features")
    
    features_df = df[all_features].copy()
    features_df = features_df.fillna(features_df.median())
    
    target = df['price'].copy()
    
    return features_df, target, all_features


def scale_features(df: pd.DataFrame, feature_names: list) -> tuple:
    """Apply StandardScaler to numerical features (Rubric B1)."""
    
    # Identify columns to scale (not binary)
    binary_prefixes = ['room_type_', 'amenity_']
    numerical_cols = [c for c in feature_names 
                     if not any(c.startswith(p) for p in binary_prefixes)]
    
    scaler = StandardScaler()
    scaled_df = df.copy()
    
    if numerical_cols:
        scaled_df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
        print(f"Applied StandardScaler to {len(numerical_cols)} features")
    
    return scaled_df, scaler


def save_clean_data(features: pd.DataFrame, target: pd.Series, output_path: str):
    """Save the cleaned data."""
    output_df = features.copy()
    output_df['price'] = target.values
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    output_df.to_csv(output_path, index=False)
    
    print(f"Saved: {output_path}")
    print(f"Shape: {len(output_df)} rows × {len(output_df.columns)} columns")


def main():
    """Main preprocessing pipeline."""
    print("=" * 60)
    print("WGU D683 - Airbnb Price Prediction")
    print("Clean & Simple Strategy with Target Encoding")
    print("=" * 60)
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_path = os.path.join(base_dir, 'listings.csv')
    output_path = os.path.join(base_dir, 'data', 'clean_data.csv')
    
    print("\n[1] Loading Data")
    df = load_data(input_path)
    
    print("\n[2] Removing Inactive Listings")
    df = remove_inactive_listings(df)
    
    print("\n[3] Cleaning Price")
    df = clean_price_column(df)
    
    print("\n[4] Removing Outliers (IQR)")
    df = remove_price_outliers(df)
    
    print("\n[5] Parsing Bathrooms")
    df = parse_bathrooms_text(df)
    
    print("\n[6] Parsing Amenities")
    df = parse_amenities(df, top_n=40)
    
    print("\n[7] Target Encoding Neighbourhoods")
    df = target_encode_neighbourhood(df)
    
    print("\n[8] Encoding Room Type")
    df = encode_room_type(df)
    
    print("\n[9] Imputing Missing Values")
    df = impute_missing_values(df)
    
    print("\n[10] Selecting Features")
    features, target, feature_names = select_features(df)
    
    print("\n[11] Scaling Features")
    features_scaled, scaler = scale_features(features, feature_names)
    
    print("\n[12] Saving Data")
    save_clean_data(features_scaled, target, output_path)
    
    print("\n" + "=" * 60)
    print(f"Done! Price range: ${target.min():.2f} - ${target.max():.2f}")
    print("=" * 60)
    
    return features_scaled, target


if __name__ == "__main__":
    main()
