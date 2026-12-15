import os
import joblib
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


# -----------------------------------------
# 1. Define project paths
# -----------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "best_classification_model.pkl"
)

DATA_PATH = os.path.join(
    BASE_DIR, "data", "classification", "wine.csv"
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")
FIGURE_DIR = os.path.join(REPORT_DIR, "figures")

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


# -----------------------------------------
# 2. Load trained classification model
# -----------------------------------------

def load_model():

    print("\nLoading trained classification model...")

    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully!")

    return model


# -----------------------------------------
# 3. Extract feature importance
# -----------------------------------------

def calculate_feature_importance(model):

    print("\nCalculating feature importance...")

    # Get the Random Forest model from pipeline
    random_forest = model.named_steps["model"]

    # Get feature importance values
    importance_values = random_forest.feature_importances_

    # Load dataset to obtain feature names
    data = pd.read_csv(DATA_PATH)

    feature_names = data.drop(columns=["target"]).columns

    # Create DataFrame
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    # Sort features from highest to lowest importance
    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    print("\nFeature Importance Ranking:")
    print(importance_df.to_string(index=False))

    return importance_df


# -----------------------------------------
# 4. Save feature importance report
# -----------------------------------------

def save_feature_importance(importance_df):

    output_path = os.path.join(
        REPORT_DIR, "feature_importance.csv"
    )

    importance_df.to_csv(output_path, index=False)

    print("\nFeature importance report saved!")
    print(output_path)


# -----------------------------------------
# 5. Visualize feature importance
# -----------------------------------------

def plot_feature_importance(importance_df):

    print("\nGenerating feature importance graph...")

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature"
    )

    plt.title("Wine Classification - Feature Importance")
    plt.xlabel("Importance Score")
    plt.ylabel("Features")

    plt.tight_layout()

    output_path = os.path.join(
        FIGURE_DIR, "feature_importance.png"
    )

    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    plt.close()

    print("Feature importance graph saved!")
    print(output_path)


# -----------------------------------------
# 6. Main function
# -----------------------------------------

def main():

    print("=" * 50)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("=" * 50)

    model = load_model()

    importance_df = calculate_feature_importance(model)

    save_feature_importance(importance_df)

    plot_feature_importance(importance_df)

    print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED!")


# -----------------------------------------
# 7. Run program
# -----------------------------------------

if __name__ == "__main__":
    main()