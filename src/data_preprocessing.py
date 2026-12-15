"""
KodeBitz Week 3
Supervised Learning: Regression & Classification

Module: Data Preprocessing

Responsibilities:
1. Load regression and classification datasets.
2. Inspect and clean datasets.
3. Handle missing values.
4. Separate features and target.
5. Split data into training and testing sets.
6. Create preprocessing pipelines.
"""

# ==========================================
# 1. IMPORT LIBRARIES
# ==========================================

import pandas as pd

from pathlib import Path

from sklearn.datasets import (
    fetch_california_housing,
    load_wine
)

from sklearn.model_selection import train_test_split

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import StandardScaler

from sklearn.pipeline import Pipeline


# ==========================================
# 2. PROJECT DIRECTORY CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REGRESSION_DATA = PROJECT_ROOT / "data" / "regression"

CLASSIFICATION_DATA = PROJECT_ROOT / "data" / "classification"

# Create directories if they don't exist

REGRESSION_DATA.mkdir(parents=True, exist_ok=True)

CLASSIFICATION_DATA.mkdir(parents=True, exist_ok=True)


# ==========================================
# 3. LOAD REGRESSION DATASET
# ==========================================

def load_regression_data():

    print("\n[INFO] Loading California Housing Dataset...")

    dataset = fetch_california_housing(as_frame=True)

    df = dataset.frame.copy()

    # Save dataset
    file_path = REGRESSION_DATA / "california_housing.csv"

    df.to_csv(file_path, index=False)

    print("[SUCCESS] Regression dataset loaded.")

    print("Dataset Shape:", df.shape)

    return df


# ==========================================
# 4. LOAD CLASSIFICATION DATASET
# ==========================================

def load_classification_data():

    print("\n[INFO] Loading Wine Dataset...")

    dataset = load_wine(as_frame=True)

    df = dataset.frame.copy()

    # Save dataset
    file_path = CLASSIFICATION_DATA / "wine.csv"

    df.to_csv(file_path, index=False)

    print("[SUCCESS] Classification dataset loaded.")

    print("Dataset Shape:", df.shape)

    return df


# ==========================================
# 5. DATA INSPECTION
# ==========================================

def inspect_data(df, dataset_name):

    print(f"\n========== {dataset_name} INSPECTION ==========")

    print("\nFirst Five Records:")

    print(df.head())

    print("\nDataset Information:")

    print(df.info())

    print("\nMissing Values:")

    print(df.isnull().sum())

    print("\nDuplicate Records:")

    print(df.duplicated().sum())

    print("\nStatistical Summary:")

    print(df.describe())


# ==========================================
# 6. DATA CLEANING
# ==========================================

def clean_data(df):

    print("\n[INFO] Cleaning dataset...")

    original_shape = df.shape

    # Remove duplicate records
    df = df.drop_duplicates().copy()

    # Display missing values
    missing_values = df.isnull().sum()

    print("\nMissing Values:")

    print(missing_values)

    print("\nDuplicates Removed:", original_shape[0] - df.shape[0])

    print("Original Shape:", original_shape)

    print("Cleaned Shape:", df.shape)

    return df


# ==========================================
# 7. FEATURE AND TARGET SEPARATION
# ==========================================

def separate_features_target(df, target_column):

    if target_column not in df.columns:

        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    # Independent variables
    X = df.drop(columns=[target_column])

    # Dependent variable
    y = df[target_column]

    print("\n[INFO] Features and target separated.")

    print("Feature Shape:", X.shape)

    print("Target Shape:", y.shape)

    return X, y


# ==========================================
# 8. CREATE PREPROCESSING PIPELINE
# ==========================================

def create_preprocessing_pipeline():

    preprocessing_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "scaler",
            StandardScaler()
        )

    ])

    return preprocessing_pipeline


# ==========================================
# 9. TRAIN-TEST SPLITTING
# ==========================================

def prepare_data(X, y, classification=False):

    print("\n[INFO] Splitting dataset...")

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=0.2,

        random_state=42,

        stratify=y if classification else None

    )

    # Create preprocessing pipeline
    preprocessing_pipeline = create_preprocessing_pipeline()

    print("\n[SUCCESS] Dataset splitting completed.")

    print("Training Features:", X_train.shape)

    print("Testing Features:", X_test.shape)

    print("Training Target:", y_train.shape)

    print("Testing Target:", y_test.shape)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessing_pipeline
    )


# ==========================================
# 10. REGRESSION PREPROCESSING
# ==========================================

def preprocess_regression():

    print("\n\n===================================")

    print("REGRESSION DATA PREPROCESSING")

    print("===================================")

    # Load dataset
    df = load_regression_data()

    # Inspect dataset
    inspect_data(df, "REGRESSION")

    # Clean dataset
    df = clean_data(df)

    # Separate features and target
    X, y = separate_features_target(
        df,
        "MedHouseVal"
    )

    # Split dataset
    result = prepare_data(
        X,
        y,
        classification=False
    )

    return result


# ==========================================
# 11. CLASSIFICATION PREPROCESSING
# ==========================================

def preprocess_classification():

    print("\n\n===================================")

    print("CLASSIFICATION DATA PREPROCESSING")

    print("===================================")

    # Load dataset
    df = load_classification_data()

    # Inspect dataset
    inspect_data(df, "CLASSIFICATION")

    # Clean dataset
    df = clean_data(df)

    # Separate features and target
    X, y = separate_features_target(
        df,
        "target"
    )

    # Split dataset
    result = prepare_data(
        X,
        y,
        classification=True
    )

    return result


# ==========================================
# 12. MAIN EXECUTION
# ==========================================

def main():

    print("\n")
    print("=" * 55)

    print("KODEBITZ WEEK 3")

    print("SUPERVISED LEARNING - DATA PREPROCESSING")

    print("=" * 55)

    # Regression preprocessing
    regression_data = preprocess_regression()

    # Classification preprocessing
    classification_data = preprocess_classification()

    print("\n")
    print("=" * 55)

    print("DATA PREPROCESSING COMPLETED SUCCESSFULLY!")

    print("=" * 55)

    print("\nRegression Training Shape:",
          regression_data[0].shape)

    print("Classification Training Shape:",
          classification_data[0].shape)

    print("\nBoth datasets are ready for model development.")

    print("\nNext Step: Regression Model Training")


# ==========================================
# 13. PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()