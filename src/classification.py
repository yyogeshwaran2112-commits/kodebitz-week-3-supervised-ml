# ============================================================
# KODEBITZ WEEK 3 - SUPERVISED MACHINE LEARNING
# MULTI-CLASS CLASSIFICATION
# ============================================================

import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    cross_validate,
    RandomizedSearchCV
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
    auc
)

from sklearn.preprocessing import label_binarize

# Import preprocessing function
sys.path.append(os.path.dirname(__file__))

from data_preprocessing import preprocess_classification


# ============================================================
# 1. CREATE REQUIRED DIRECTORIES
# ============================================================

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)
os.makedirs("reports/figures", exist_ok=True)


# ============================================================
# 2. INITIALIZE CLASSIFICATION MODELS
# ============================================================

def initialize_models():

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=42
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=1
        )
    }

    return models


# ============================================================
# 3. PERFORM CROSS VALIDATION
# ============================================================

def evaluate_cross_validation(models, X_train, y_train, preprocessor):

    print("\n========== CROSS VALIDATION ==========\n")

    results = []

    for name, model in models.items():

        from sklearn.pipeline import Pipeline

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=5,
            scoring=[
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro"
            ],
            n_jobs=1
        )

        accuracy = np.mean(scores["test_accuracy"])
        precision = np.mean(scores["test_precision_macro"])
        recall = np.mean(scores["test_recall_macro"])
        f1 = np.mean(scores["test_f1_macro"])

        results.append({

            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1

        })

        print(f"Model: {name}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print("-----------------------------------")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "reports/classification_cv_results.csv",
        index=False
    )

    return results_df


# ============================================================
# 4. RANDOM FOREST HYPERPARAMETER TUNING
# ============================================================

def tune_random_forest(X_train, y_train, preprocessor):

    print("\n========== HYPERPARAMETER TUNING ==========\n")

    from sklearn.pipeline import Pipeline

    pipeline = Pipeline([

        ("preprocessor", preprocessor),

        ("model", RandomForestClassifier(
            random_state=42,
            n_jobs=1
        ))

    ])

    parameters = {

        "model__n_estimators": [100, 150, 200],

        "model__max_depth": [10, 20, 30, None],

        "model__min_samples_split": [2, 5, 10],

        "model__min_samples_leaf": [1, 2, 4],

        "model__max_features": ["sqrt", "log2"]

    }

    search = RandomizedSearchCV(

        estimator=pipeline,

        param_distributions=parameters,

        n_iter=10,

        cv=3,

        scoring="accuracy",

        random_state=42,

        n_jobs=1

    )

    search.fit(X_train, y_train)

    print("Best Parameters:")
    print(search.best_params_)

    print("\nBest Cross Validation Accuracy:")
    print(round(search.best_score_, 4))

    return search.best_estimator_


# ============================================================
# 5. EVALUATE FINAL CLASSIFICATION MODEL
# ============================================================

def evaluate_model(model, X_test, y_test):

    print("\n========== FINAL MODEL EVALUATION ==========\n")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    print("\nClassification Report:\n")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    metrics = {

        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1

    }

    metrics_df = pd.DataFrame([metrics])

    metrics_df.to_csv(
        "reports/classification_metrics.csv",
        index=False
    )

    return predictions


# ============================================================
# 6. CONFUSION MATRIX
# ============================================================
def create_confusion_matrix(y_test, predictions):

    print("\n========== CREATING CONFUSION MATRIX ==========\n")

    matrix = confusion_matrix(y_test, predictions)

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Class 0", "Class 1", "Class 2"],
        yticklabels=["Class 0", "Class 1", "Class 2"],
        ax=ax
    )

    ax.set_title("Multi-Class Confusion Matrix")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    fig.tight_layout()

    fig.savefig(
        "reports/figures/confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("[SUCCESS] Confusion matrix saved successfully.")

# ============================================================
# 7. MULTI-CLASS ROC-AUC CURVE
# ============================================================

def create_roc_auc_curve(model, X_test, y_test):

    print("\n========== CREATING ROC-AUC CURVE ==========\n")

    # Get prediction probabilities
    probabilities = model.predict_proba(X_test)

    classes = model.classes_

    # Convert target into binary format
    y_test_binary = label_binarize(
        y_test,
        classes=classes
    )

    # Create figure
    fig, ax = plt.subplots(figsize=(9, 7))

    # Generate ROC curve for each class
    for i, class_label in enumerate(classes):

        fpr, tpr, _ = roc_curve(
            y_test_binary[:, i],
            probabilities[:, i]
        )

        roc_auc = auc(fpr, tpr)

        ax.plot(
            fpr,
            tpr,
            label=f"Class {class_label} (AUC = {roc_auc:.2f})"
        )

    # Random classifier reference line
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set_title("Multi-Class ROC-AUC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.legend()
    ax.grid()

    fig.tight_layout()

    # Save figure
    fig.savefig(
        "reports/figures/roc_auc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("[SUCCESS] ROC-AUC curve saved.")

    # Calculate macro ROC-AUC
    macro_auc = roc_auc_score(
        y_test,
        probabilities,
        multi_class="ovr",
        average="macro"
    )

    print(f"[SUCCESS] Macro ROC-AUC Score: {macro_auc:.4f}")


# ============================================================
# 8. MAIN FUNCTION
# ============================================================

def main():

    print("\n============================================")
    print(" KODEBITZ WEEK 3 - CLASSIFICATION PROJECT")
    print("============================================")

    # Load and preprocess dataset
    print("\nLoading Wine Classification Dataset...")

    X_train, X_test, y_train, y_test, preprocessor = (
        preprocess_classification()
    )

    print("\nDataset loaded successfully.")

    print("Training data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)

    # Initialize models
    models = initialize_models()

    # Cross-validation
    evaluate_cross_validation(
        models,
        X_train,
        y_train,
        preprocessor
    )

    # Hyperparameter tuning
    best_model = tune_random_forest(
        X_train,
        y_train,
        preprocessor
    )

    # Evaluate final model
    predictions = evaluate_model(
        best_model,
        X_test,
        y_test
    )

    # Confusion matrix
    create_confusion_matrix(
        y_test,
        predictions
    )

    # ROC-AUC curve
    create_roc_auc_curve(
        best_model,
        X_test,
        y_test
    )

    # Save final model
    joblib.dump(
        best_model,
        "models/best_classification_model.pkl"
    )

    print("\nModel saved successfully.")

    print("\n============================================")
    print(" CLASSIFICATION COMPLETED SUCCESSFULLY!")
    print("============================================")


# ============================================================
# 9. EXECUTE PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
