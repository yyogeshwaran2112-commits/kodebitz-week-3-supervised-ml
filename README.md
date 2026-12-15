# KodeBitz Week 3 – Supervised Machine Learning

An end-to-end Supervised Machine Learning project implementing regression and multi-class classification with hyperparameter tuning, cross-validation, model evaluation, feature importance analysis, and an interactive Streamlit dashboard.

## Live Application

https://kodebitz-week-3-supervised-ml-82esfhpczxmrvgycdsdno6.streamlit.app/

## Project Overview

This project demonstrates the practical implementation of supervised machine learning algorithms using Python and Scikit-learn.

It covers two major machine learning tasks:

1. Regression – Predicting continuous numerical values using the California Housing dataset.
2. Multi-Class Classification – Classifying wine categories using the Wine dataset.

The trained models are integrated into a Streamlit web application, allowing users to interact with the machine learning models and explore their performance.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit
- Jupyter Notebook
- Git and GitHub

## Project Structure

```text
kodebitz-week-3/
│
├── data/
│   ├── regression/
│   │   └── california_housing.csv
│   └── classification/
│       └── wine.csv
│
├── models/
│   ├── best_classification_model.pkl
│   └── best_regression_model_compressed.pkl
│
├── notebooks/
│   ├── classification_analysis.ipynb
│   └── regression_analysis.ipynb
│
├── reports/
│   ├── classification_cv_results.csv
│   ├── classification_learning_curve.csv
│   ├── classification_metrics.csv
│   ├── cross_validation_results.csv
│   ├── feature_importance.csv
│   ├── regression_learning_curve.csv
│   ├── regression_metrics.csv
│   └── figures/
│
├── src/
│   ├── classification.py
│   ├── data_preprocessing.py
│   ├── feature_importance.py
│   ├── hyperparameter_tuning.py
│   ├── model_evaluation.py
│   └── regression.py
│
├── app.py
├── compress_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Datasets

### 1. California Housing Dataset

Used for the regression task.

- Dataset size: 20,640 records
- Features: 8
- Objective: Predict housing values.

### 2. Wine Dataset

Used for the multi-class classification task.

- Dataset size: 178 records
- Features: 13
- Classes: 3
- Objective: Classify wine samples into different categories.

## Machine Learning Implementation

### Regression

- Data preprocessing
- Model training
- Hyperparameter tuning
- Cross-validation
- Model evaluation
- Regression learning curve analysis

Evaluation metrics:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

### Classification

- Data preprocessing
- Random Forest classification
- Hyperparameter tuning
- Cross-validation
- Confusion matrix
- ROC-AUC evaluation
- Classification learning curve analysis

Evaluation metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC

## Model Performance

### Regression Results

| Metric | Score |
|---|---:|
| MAE | 0.3286 |
| MSE | 0.2454 |
| RMSE | 0.4954 |
| R² Score | 0.8127 |

### Classification Results

| Metric | Score |
|---|---:|
| Accuracy | 1.000 |
| Precision | 1.000 |
| Recall | 1.000 |
| F1-score | 1.000 |
| ROC-AUC | 1.000 |

Note: Classification results were obtained from a test set of 36 samples. These results should be interpreted in the context of the small dataset and test sample size.

## Feature Importance Analysis

Feature importance analysis was performed to identify the features that contribute most to classification predictions.

Some important features identified include:

- Color Intensity
- Flavanoids
- Proline
- Alcohol
- Hue

Visualizations were generated to understand feature contributions and model behaviour.

## Learning Curve Analysis

Learning curves were generated for both regression and classification models.

This analysis helps understand:

- Training performance
- Validation performance
- Bias and variance behaviour
- Model generalization

## Streamlit Web Application

The project includes an interactive Streamlit dashboard with the following sections:

- Home
- Regression Prediction
- Classification Prediction
- Model Performance
- Feature Importance
- Model Insights

Live application:

https://kodebitz-week-3-supervised-ml-82esfhpczxmrvgycdsdno6.streamlit.app/

## How to Run Locally

### Step 1: Clone the Repository

```bash
git clone https://github.com/yyogeshwaran2112-commits/kodebitz-week-3-supervised-ml.git
```

### Step 2: Navigate to the Project Folder

```bash
cd kodebitz-week-3-supervised-ml
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Project Outcomes

Through this project, I gained practical experience in:

- Implementing regression and classification models.
- Performing hyperparameter tuning.
- Applying cross-validation techniques.
- Evaluating machine learning models.
- Understanding bias and variance using learning curves.
- Analyzing feature importance.
- Saving and loading trained machine learning models.
- Building interactive applications using Streamlit.
- Deploying machine learning applications using Streamlit Community Cloud.

## Deployment

The application is deployed using Streamlit Community Cloud.

Live Demo: https://kodebitz-week-3-supervised-ml-82esfhpczxmrvgycdsdno6.streamlit.app/

## Author

Y. Yogeshwaran

B.Tech Information Technology Student

Rajalakshmi Engineering College

GitHub: https://github.com/yyogeshwaran2112-commits

## Acknowledgement

This project was developed as part of the KodeBitz Week 3 Supervised Machine Learning task.
