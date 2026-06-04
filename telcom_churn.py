# %%
# ============================================================
# TELECOM CUSTOMER CHURN PREDICTION PROJECT
# ============================================================
# https://www.kaggle.com/datasets/shilongzhuang/telecom-customer-churn-by-maven-analytics/data?select=telecom_customer_churn.csv
# =========================
# 1. IMPORT LIBRARIES
# =========================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score
)

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)

# Ignore warnings
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 2. LOAD DATASET
# ============================================================

# Change path if needed
df = pd.read_csv("/content/telecom_customer_churn.csv")

print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

# ============================================================
# 3. DATA UNDERSTANDING
# ============================================================

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# ============================================================
# 4. DATA CLEANING
# ============================================================

# Remove leakage columns
# These columns reveal churn information directly
leakage_columns = [
    'Customer ID',
    'Churn Category',
    'Churn Reason'
]

df.drop(columns=leakage_columns, inplace=True)

# Remove customers with status "Joined"
df = df[df['Customer Status'] != 'Joined']

# Create binary target variable
# Stayed = 0
# Churned = 1

df['Churn'] = df['Customer Status'].map({
    'Stayed': 0,
    'Churned': 1
})

# Drop original target column
df.drop(columns=['Customer Status'], inplace=True)

# ============================================================
# 5. HANDLE MISSING VALUES
# ============================================================

# Fill categorical missing values with mode
for col in df.select_dtypes(include='object').columns:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Fill numerical missing values with median
for col in df.select_dtypes(exclude='object').columns:
    df[col].fillna(df[col].median(), inplace=True)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum().sum())

# ============================================================
# 6. FEATURE ENGINEERING
# ============================================================

# Tenure groups
df['Tenure Group'] = pd.cut(
    df['Tenure in Months'],
    bins=[0, 12, 24, 48, 72],
    labels=[
        '0-1 Year',
        '1-2 Years',
        '2-4 Years',
        '4-6 Years'
    ]
)

# Average revenue per month
df['Avg Revenue Per Month'] = (
    df['Total Revenue'] /
    (df['Tenure in Months'] + 1)
)

# ============================================================
# 7. EXPLORATORY DATA ANALYSIS
# ============================================================

# -------------------------
# Churn Distribution
# -------------------------

plt.figure(figsize=(6,4))
sns.countplot(x='Churn', data=df)
plt.title("Churn Distribution")
plt.show()

# -------------------------
# Contract Type vs Churn
# -------------------------

plt.figure(figsize=(8,5))
sns.countplot(x='Contract', hue='Churn', data=df)
plt.title("Contract Type vs Churn")
plt.xticks(rotation=45)
plt.show()

# -------------------------
# Internet Type vs Churn
# -------------------------

plt.figure(figsize=(8,5))
sns.countplot(x='Internet Type', hue='Churn', data=df)
plt.title("Internet Type vs Churn")
plt.xticks(rotation=45)
plt.show()

# -------------------------
# Payment Method vs Churn
# -------------------------

plt.figure(figsize=(8,5))
sns.countplot(x='Payment Method', hue='Churn', data=df)
plt.title("Payment Method vs Churn")
plt.xticks(rotation=45)
plt.show()

# -------------------------
# Correlation Heatmap
# -------------------------

numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(18,12))

sns.heatmap(
    numeric_df.corr(),
    cmap='coolwarm',
    annot=True,
    fmt='.2f',
    linewidths=0.5,
    square=False
)

plt.title("Correlation Heatmap")
plt.show()

# ============================================================
# 8. FEATURE ENCODING
# ============================================================

# One-hot encoding
df_encoded = pd.get_dummies(df, drop_first=True)

print("\nEncoded Dataset Shape:", df_encoded.shape)

# ============================================================
# 9. SPLIT FEATURES AND TARGET
# ============================================================

X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']

# ============================================================
# 10. TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Set Shape:", X_train.shape)
print("Testing Set Shape:", X_test.shape)

# ============================================================
# 11. FEATURE SCALING
# ============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================
# 12. MODEL TRAINING & HYPERPARAMETER TUNING
# ============================================================

print("\n==============================")
print("MODEL TRAINING & TUNING")
print("==============================")

models = {

    "Logistic Regression": {
        "model": LogisticRegression(max_iter=2000, random_state=42),
        "params": {
            "C": [0.01, 0.1, 1, 10],
            "solver": ["liblinear", "lbfgs"]
        },
        "scaled": True
    },

    "Decision Tree": {
        "model": DecisionTreeClassifier(random_state=42),
        "params": {
            "max_depth": [3, 5, 10, None],
            "min_samples_split": [2, 5, 10],
            "criterion": ["gini", "entropy"]
        },
        "scaled": False
    },

    "Random Forest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            "n_estimators": [100, 200, 300],
            "max_depth": [5, 10, None],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2]
        },
        "scaled": False
    }
}

best_models = {}
results = []

# ============================================================
# 13. TRAIN, TUNE & EVALUATE MODELS
# ============================================================

for name, config in models.items():

    print(f"\nTuning {name}...")

    X_train_used = X_train_scaled if config["scaled"] else X_train
    X_test_used = X_test_scaled if config["scaled"] else X_test
    X_full_used = scaler.fit_transform(X) if config["scaled"] else X

    grid = GridSearchCV(
        estimator=config["model"],
        param_grid=config["params"],
        cv=5,
        scoring='f1',
        n_jobs=-1
    )

    grid.fit(X_train_used, y_train)

    best_model = grid.best_estimator_

    best_models[name] = best_model

    predictions = best_model.predict(X_test_used)

    probabilities = best_model.predict_proba(X_test_used)[:,1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    roc_auc = roc_auc_score(y_test, probabilities)

    cv_scores = cross_val_score(
        best_model,
        X_full_used,
        y,
        cv=5,
        scoring='f1'
    )

    results.append([
        name,
        accuracy,
        precision,
        recall,
        f1,
        roc_auc,
        cv_scores.mean()
    ])

    print("Best Parameters:", grid.best_params_)
    print("Accuracy :", round(accuracy,4))
    print("Precision:", round(precision,4))
    print("Recall   :", round(recall,4))
    print("F1 Score :", round(f1,4))
    print("ROC AUC  :", round(roc_auc,4))
    print("CV F1    :", round(cv_scores.mean(),4))

# ============================================================
# 14. MODEL EVALUATION
# ============================================================

def evaluate_model(model_name,
                   model,
                   X_test,
                   y_test):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:,1]

    print(f"\n{'='*50}")
    print(model_name)
    print('='*50)

    print(classification_report(y_test, predictions))

    # Confusion Matrix

    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(5,4))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues'
    )

    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    # ROC Curve

    fpr, tpr, _ = roc_curve(y_test, probabilities)

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    plt.figure(figsize=(6,4))

    plt.plot(
        fpr,
        tpr,
        label=f"AUC = {roc_auc:.4f}"
    )

    plt.plot(
        [0,1],
        [0,1],
        linestyle='--'
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{model_name} ROC Curve")
    plt.legend()
    plt.show()

# Model Evaluation

evaluate_model(
    "Logistic Regression",
    best_models["Logistic Regression"],
    X_test_scaled,
    y_test
)

evaluate_model(
    "Decision Tree",
    best_models["Decision Tree"],
    X_test,
    y_test
)

evaluate_model(
    "Random Forest",
    best_models["Random Forest"],
    X_test,
    y_test
)


  # ============================================================
# 15. MODEL COMPARISON
# ============================================================

comparison_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
        "CV F1 Score"
    ]
)

comparison_df = comparison_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n==============================")
print("MODEL COMPARISON")
print("==============================")

print(comparison_df.round(4))

# ============================================================
# 16. BEST MODEL
# ============================================================

best_model_name = comparison_df.iloc[0]["Model"]

print("\n==============================")
print("BEST MODEL")
print("==============================")

print("Best Performing Model:", best_model_name)

print("\nPerformance Metrics:")
print(
    comparison_df.iloc[0]
)

