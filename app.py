# ============================================================
# MACHINE LEARNING DASHBOARD
# Regression + Multi-Class Classification
# ============================================================

import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="KodeBitz | Machine Learning Studio",
    page_icon="🤖",
    layout="wide"
)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
FIGURE_DIR = os.path.join(REPORT_DIR, "figures")


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_regression_model():

    path = os.path.join(
        MODEL_DIR,
        "best_regression_model_compressed.pkl"
    )

    if os.path.exists(path):
        return joblib.load(path)

    return None


@st.cache_resource
def load_classification_model():

    path = os.path.join(
        MODEL_DIR,
        "best_classification_model.pkl"
    )

    if os.path.exists(path):
        return joblib.load(path)

    return None


regression_model = load_regression_model()
classification_model = load_classification_model()


# ============================================================
# DATASET FEATURES
# ============================================================

REGRESSION_FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude"
]


CLASSIFICATION_FEATURES = [
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280/od315_of_diluted_wines",
    "proline"
]


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🤖 KodeBitz ML Studio")

st.sidebar.caption("Supervised Machine Learning Project")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home",
        "Regression Prediction",
        "Classification Prediction",
        "Model Performance",
        "Feature Importance",
        "Model Insights"
    ]
)

st.sidebar.markdown("---")

st.sidebar.write("Developed as a Week 3 ML Project.")

st.sidebar.caption("Regression | Classification | Evaluation")


# ============================================================
# HOME PAGE
# ============================================================

if page == "Home":

    st.title("🤖 Machine Learning Studio")

    st.markdown(
        """
        ### Welcome to the KodeBitz Machine Learning Dashboard

        An interactive application demonstrating supervised
        machine learning through regression and classification.
        """
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "ML Categories",
            "02"
        )

    with col2:
        st.metric(
            "Datasets",
            "02"
        )

    with col3:
        st.metric(
            "Algorithms Compared",
            "06"
        )

    st.markdown("---")

    st.subheader("Project Modules")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 🏠 Regression")

        st.write(
            """
            California Housing Dataset

            - Linear Regression
            - Decision Tree Regressor
            - Random Forest Regressor
            - Hyperparameter tuning
            """
        )

    with col2:

        st.markdown("### 🍷 Classification")

        st.write(
            """
            Wine Classification Dataset

            - Logistic Regression
            - Decision Tree Classifier
            - Random Forest Classifier
            - Multi-class ROC-AUC
            """
        )

    st.markdown("---")

    if regression_model is not None and classification_model is not None:

        st.success("Both trained machine learning models are loaded.")

    else:

        st.warning(
            "One or more models are missing. "
            "Check the models folder."
        )


# ============================================================
# REGRESSION PREDICTION
# ============================================================

elif page == "Regression Prediction":

    st.title("🏠 California Housing Price Prediction")

    st.write(
        "Enter the housing details to estimate the median house value."
    )

    if regression_model is None:

        st.error("Regression model not found.")

    else:

        col1, col2 = st.columns(2)

        with col1:

            med_inc = st.number_input(
                "Median Income",
                min_value=0.0,
                max_value=20.0,
                value=3.5
            )

            house_age = st.number_input(
                "House Age",
                min_value=1.0,
                max_value=100.0,
                value=20.0
            )

            ave_rooms = st.number_input(
                "Average Rooms",
                min_value=1.0,
                max_value=20.0,
                value=5.0
            )

            ave_bedrms = st.number_input(
                "Average Bedrooms",
                min_value=0.1,
                max_value=10.0,
                value=1.0
            )

        with col2:

            population = st.number_input(
                "Population",
                min_value=1.0,
                max_value=50000.0,
                value=1000.0
            )

            ave_occup = st.number_input(
                "Average Occupancy",
                min_value=0.1,
                max_value=20.0,
                value=3.0
            )

            latitude = st.number_input(
                "Latitude",
                min_value=32.0,
                max_value=42.0,
                value=34.0
            )

            longitude = st.number_input(
                "Longitude",
                min_value=-125.0,
                max_value=-114.0,
                value=-118.0
            )

        if st.button(
            "Predict House Value",
            use_container_width=True
        ):

            input_data = pd.DataFrame(
                [[
                    med_inc,
                    house_age,
                    ave_rooms,
                    ave_bedrms,
                    population,
                    ave_occup,
                    latitude,
                    longitude
                ]],
                columns=REGRESSION_FEATURES
            )

            prediction = regression_model.predict(input_data)[0]

            # California Housing target is in units of $100,000.
            predicted_dollars = prediction * 100000

            st.success("Prediction completed!")

            st.metric(
                "Estimated Median House Value",
                f"${predicted_dollars:,.2f}"
            )

            st.caption(
                "This is a model estimate, not a real estate valuation."
            )


# ============================================================
# CLASSIFICATION PREDICTION
# ============================================================

elif page == "Classification Prediction":

    st.title("🍷 Wine Classification")

    st.write(
        "Enter wine chemical properties to predict its class."
    )

    if classification_model is None:

        st.error("Classification model not found.")

    else:

        st.subheader("Wine Chemical Properties")

        col1, col2 = st.columns(2)

        with col1:

            alcohol = st.number_input(
                "Alcohol",
                value=13.0
            )

            malic_acid = st.number_input(
                "Malic Acid",
                value=2.0
            )

            ash = st.number_input(
                "Ash",
                value=2.3
            )

            alcalinity = st.number_input(
                "Alcalinity of Ash",
                value=19.0
            )

            magnesium = st.number_input(
                "Magnesium",
                value=100.0
            )

            total_phenols = st.number_input(
                "Total Phenols",
                value=2.5
            )

            flavanoids = st.number_input(
                "Flavanoids",
                value=2.5
            )

        with col2:

            nonflavanoid = st.number_input(
                "Nonflavanoid Phenols",
                value=0.3
            )

            proanthocyanins = st.number_input(
                "Proanthocyanins",
                value=1.5
            )

            color_intensity = st.number_input(
                "Color Intensity",
                value=5.0
            )

            hue = st.number_input(
                "Hue",
                value=1.0
            )

            od280 = st.number_input(
                "OD280/OD315 of Diluted Wines",
                value=3.0
            )

            proline = st.number_input(
                "Proline",
                value=750.0
            )

        if st.button(
            "Classify Wine",
            use_container_width=True
        ):

            input_data = pd.DataFrame(
                [[
                    alcohol,
                    malic_acid,
                    ash,
                    alcalinity,
                    magnesium,
                    total_phenols,
                    flavanoids,
                    nonflavanoid,
                    proanthocyanins,
                    color_intensity,
                    hue,
                    od280,
                    proline
                ]],
                columns=CLASSIFICATION_FEATURES
            )

            prediction = classification_model.predict(input_data)[0]

            probabilities = classification_model.predict_proba(
                input_data
            )[0]

            st.success("Classification completed!")

            st.metric(
                "Predicted Wine Class",
                f"Class {prediction}"
            )

            st.subheader("Prediction Probabilities")

            probability_df = pd.DataFrame({
                "Wine Class": [
                    f"Class {i}" for i in range(len(probabilities))
                ],
                "Probability": probabilities
            })

            st.bar_chart(
                probability_df.set_index("Wine Class")
            )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.title("📊 Model Performance")

    st.write(
        "Explore the evaluation metrics of the trained models."
    )

    regression_path = os.path.join(
        REPORT_DIR,
        "regression_metrics.csv"
    )

    classification_path = os.path.join(
        REPORT_DIR,
        "classification_metrics.csv"
    )

    st.subheader("Regression Metrics")

    if os.path.exists(regression_path):

        regression_metrics = pd.read_csv(regression_path)

        st.dataframe(
            regression_metrics,
            use_container_width=True
        )

    else:

        st.info("Regression metrics file not found.")

    st.subheader("Classification Metrics")

    if os.path.exists(classification_path):

        classification_metrics = pd.read_csv(
            classification_path
        )

        st.dataframe(
            classification_metrics,
            use_container_width=True
        )

    else:

        st.info("Classification metrics file not found.")

    st.markdown("---")

    st.subheader("Classification Cross-Validation")

    cv_path = os.path.join(
        REPORT_DIR,
        "classification_cv_results.csv"
    )

    if os.path.exists(cv_path):

        cv_data = pd.read_csv(cv_path)

        st.dataframe(
            cv_data,
            use_container_width=True
        )

    else:

        st.info("Cross-validation results not found.")


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

elif page == "Feature Importance":

    st.title("🎯 Feature Importance Analysis")

    st.write(
        "Understand which features contributed most to "
        "the Random Forest classification model."
    )

    importance_path = os.path.join(
        REPORT_DIR,
        "feature_importance.csv"
    )

    figure_path = os.path.join(
        FIGURE_DIR,
        "feature_importance.png"
    )

    if os.path.exists(importance_path):

        importance_data = pd.read_csv(importance_path)

        st.dataframe(
            importance_data,
            use_container_width=True
        )

    else:

        st.warning("Feature importance CSV not found.")

    if os.path.exists(figure_path):

        st.image(
            figure_path,
            caption="Random Forest Feature Importance",
            use_container_width=True
        )

    else:

        st.info("Feature importance graph not found.")


# ============================================================
# MODEL INSIGHTS
# ============================================================

elif page == "Model Insights":

    st.title("📈 Bias-Variance Tradeoff Analysis")

    st.write(
        """
        Learning curves help us understand how a model performs
        on training data compared with validation data.
        """
    )

    figures = {
        "Regression Learning Curve":
            "regression_learning_curve.png",

        "Classification Learning Curve":
            "classification_learning_curve.png",

        "Confusion Matrix":
            "confusion_matrix.png",

        "ROC-AUC Curve":
            "roc_auc_curve.png"
    }

    for title, filename in figures.items():

        st.subheader(title)

        image_path = os.path.join(
            FIGURE_DIR,
            filename
        )

        if os.path.exists(image_path):

            st.image(
                image_path,
                use_container_width=True
            )

        else:

            st.info(f"{filename} has not been generated yet.")


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;">
        <p><b>KodeBitz Machine Learning Studio</b></p>
        <p>Supervised Machine Learning | Regression | Classification</p>
        <p>Built with Python, Scikit-learn and Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True
)
