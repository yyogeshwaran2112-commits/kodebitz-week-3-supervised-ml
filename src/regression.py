"""
KODEBITZ WEEK 3
Supervised Learning: Regression & Classification

Module: Regression Model Development

Algorithms:
1. Linear Regression
2. Decision Tree Regression
3. Random Forest Regression

Techniques:
1. Cross Validation
2. Hyperparameter Tuning
3. Model Evaluation
4. Model Comparison
"""

# ==========================================
# 1. IMPORT LIBRARIES
# ==========================================

import numpy as np
import pandas as pd
import joblib

from pathlib import Path

from sklearn.linear_model import LinearRegression

from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import RandomForestRegressor

from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    cross_validate,
    RandomizedSearchCV
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from data_preprocessing import preprocess_regression


# ==========================================
# 2. PROJECT DIRECTORIES
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"

REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 3. LOAD PREPROCESSED DATA
# ==========================================

def load_data():

    print("\n[INFO] Loading regression data...")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    ) = preprocess_regression()

    print("\n[SUCCESS] Regression data loaded.")

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    )


# ==========================================
# 4. CREATE MODEL PIPELINE
# ==========================================

def create_model_pipeline(preprocessor, model):

    pipeline = Pipeline([

        ("preprocessing", preprocessor),

        ("model", model)

    ])

    return pipeline


# ==========================================
# 5. INITIALIZE REGRESSION MODELS
# ==========================================

def initialize_models():

    models = {

        "Linear Regression": LinearRegression(),

        "Decision Tree": DecisionTreeRegressor(
            random_state=42
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )

    }

    return models


# ==========================================
# 6. CROSS VALIDATION
# ==========================================

def evaluate_cross_validation(
    models,
    X_train,
    y_train,
    preprocessor
):

    print("\n========== CROSS VALIDATION ==========")

    results = []

    for name, model in models.items():

        print(f"\nEvaluating {name}...")

        pipeline = create_model_pipeline(
            preprocessor,
            model
        )

        scores = cross_validate(

            pipeline,

            X_train,

            y_train,

            cv=5,

            scoring={
                "r2": "r2",
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error"
            },

            n_jobs=-1

        )

        mean_r2 = scores["test_r2"].mean()

        mean_mae = -scores["test_mae"].mean()

        mean_rmse = -scores["test_rmse"].mean()

        results.append({

            "Model": name,

            "CV R2": mean_r2,

            "CV MAE": mean_mae,

            "CV RMSE": mean_rmse

        })

        print("R2 Score:", round(mean_r2, 4))

        print("MAE:", round(mean_mae, 4))

        print("RMSE:", round(mean_rmse, 4))

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "cross_validation_results.csv",
        index=False
    )

    return results_df


# ==========================================
# 7. HYPERPARAMETER TUNING
# ==========================================

def tune_random_forest(
    X_train,
    y_train,
    preprocessor
):

    print("\n========== HYPERPARAMETER TUNING ==========")

    print("\nTuning Random Forest Regressor...")

    pipeline = create_model_pipeline(

        preprocessor,

        RandomForestRegressor(
            random_state=42,
            n_jobs=1
        )

    )

    parameter_grid = {

        "model__n_estimators": [100, 150, 200],

        "model__max_depth": [10, 20, 30, None],

        "model__min_samples_split": [2, 5, 10],

        "model__min_samples_leaf": [1, 2, 4],

        "model__max_features": [1.0, "sqrt"]

    }

    search = RandomizedSearchCV(

        estimator=pipeline,

        param_distributions=parameter_grid,

        n_iter=10,

        cv=3,

        scoring="neg_root_mean_squared_error",

        random_state=42,

        n_jobs=-1,

        verbose=1

    )

    search.fit(X_train, y_train)

    print("\n[SUCCESS] Hyperparameter tuning completed.")

    print("\nBest Parameters:")

    print(search.best_params_)

    print("\nBest Cross Validation RMSE:")

    print(round(-search.best_score_, 4))

    return search.best_estimator_


# ==========================================
# 8. MODEL EVALUATION
# ==========================================

def evaluate_model(
    model,
    X_test,
    y_test
):

    print("\n========== FINAL MODEL EVALUATION ==========")

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_test,
        predictions
    )

    print("\nMean Absolute Error:", round(mae, 4))

    print("Mean Squared Error:", round(mse, 4))

    print("Root Mean Squared Error:", round(rmse, 4))

    print("R2 Score:", round(r2, 4))

    return {

        "MAE": mae,

        "MSE": mse,

        "RMSE": rmse,

        "R2": r2

    }


# ==========================================
# 9. SAVE MODEL
# ==========================================

def save_model(model):

    model_path = MODEL_DIR / "best_regression_model.pkl"

    joblib.dump(model, model_path)

    print("\n[SUCCESS] Model saved successfully.")

    print("Model Location:", model_path)


# ==========================================
# 10. MAIN EXECUTION
# ==========================================

def main():

    print("\n")

    print("=" * 55)

    print("KODEBITZ WEEK 3")

    print("REGRESSION MODEL DEVELOPMENT")

    print("=" * 55)

    # Load data
    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    ) = load_data()

    # Initialize models
    models = initialize_models()

    # Cross validation
    comparison = evaluate_cross_validation(

        models,

        X_train,

        y_train,

        preprocessor

    )

    print("\n========== MODEL COMPARISON ==========")

    print(comparison.to_string(index=False))

    # Hyperparameter tuning
    best_model = tune_random_forest(

        X_train,

        y_train,

        preprocessor

    )

    # Final evaluation
    metrics = evaluate_model(

        best_model,

        X_test,

        y_test

    )

    # Save final results
    pd.DataFrame([metrics]).to_csv(

        REPORT_DIR / "regression_metrics.csv",

        index=False

    )

    # Save model
    save_model(best_model)

    print("\n")

    print("=" * 55)

    print("REGRESSION MODEL DEVELOPMENT COMPLETED!")

    print("=" * 55)


# ==========================================
# 11. PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()