import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.model_selection import learning_curve
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.pipeline import Pipeline

from data_preprocessing import (
    preprocess_regression,
    preprocess_classification
)


# -----------------------------------------
# 1. Project paths
# -----------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REPORT_DIR = os.path.join(BASE_DIR, "reports")
FIGURE_DIR = os.path.join(REPORT_DIR, "figures")

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


# -----------------------------------------
# 2. Bias-Variance Analysis Function
# -----------------------------------------

def analyze_bias_variance(
    model,
    X,
    y,
    scoring,
    title,
    filename
):

    print(f"\nAnalyzing: {title}")

    train_sizes, train_scores, validation_scores = learning_curve(
        model,
        X,
        y,
        cv=5,
        scoring=scoring,
        train_sizes=np.linspace(0.2, 1.0, 5),
        n_jobs=1
    )

    train_mean = np.mean(train_scores, axis=1)
    validation_mean = np.mean(validation_scores, axis=1)

    results = pd.DataFrame({
        "Training Size": train_sizes,
        "Training Score": train_mean,
        "Validation Score": validation_mean
    })

    print("\nLearning Curve Results:")
    print(results.to_string(index=False))

    # Save results
    csv_path = os.path.join(
        REPORT_DIR,
        filename.replace(".png", ".csv")
    )

    results.to_csv(csv_path, index=False)

    # Plot learning curve
    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        train_sizes,
        train_mean,
        marker="o",
        label="Training Score"
    )

    ax.plot(
        train_sizes,
        validation_mean,
        marker="o",
        label="Validation Score"
    )

    ax.set_title(title)
    ax.set_xlabel("Number of Training Samples")
    ax.set_ylabel(scoring)
    ax.legend()
    ax.grid(True)

    fig.tight_layout()

    graph_path = os.path.join(FIGURE_DIR, filename)

    fig.savefig(graph_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\nResults saved:", csv_path)
    print("Graph saved:", graph_path)


# -----------------------------------------
# 3. Regression Analysis
# -----------------------------------------

def regression_analysis():

    print("\n========== REGRESSION BIAS-VARIANCE ==========")

    X_train, X_test, y_train, y_test, preprocessor = (
        preprocess_regression()
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=100,
            max_depth=30,
            random_state=42,
            n_jobs=1
        ))
    ])

    analyze_bias_variance(
        model=model,
        X=X_train,
        y=y_train,
        scoring="r2",
        title="Regression Learning Curve",
        filename="regression_learning_curve.png"
    )


# -----------------------------------------
# 4. Classification Analysis
# -----------------------------------------

def classification_analysis():

    print("\n========== CLASSIFICATION BIAS-VARIANCE ==========")

    X_train, X_test, y_train, y_test, preprocessor = (
        preprocess_classification()
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=100,
            max_depth=30,
            random_state=42,
            n_jobs=1
        ))
    ])

    analyze_bias_variance(
        model=model,
        X=X_train,
        y=y_train,
        scoring="accuracy",
        title="Classification Learning Curve",
        filename="classification_learning_curve.png"
    )


# -----------------------------------------
# 5. Main Function
# -----------------------------------------

def main():

    print("=" * 55)
    print("BIAS-VARIANCE TRADEOFF ANALYSIS")
    print("=" * 55)

    regression_analysis()

    classification_analysis()

    print("\nBIAS-VARIANCE ANALYSIS COMPLETED SUCCESSFULLY!")


# -----------------------------------------
# 6. Run Program
# -----------------------------------------

if __name__ == "__main__":
    main()
