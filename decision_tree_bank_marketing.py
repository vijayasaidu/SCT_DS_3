#!/usr/bin/env python3
"""
decision_tree_bank_marketing.py

Builds and evaluates a Decision Tree classifier on the UCI Bank Marketing dataset
(https://archive.ics.uci.edu/ml/datasets/Bank+Marketing).

What the script does:
- Downloads / loads the 'bank-additional-full.csv' dataset
- Performs basic EDA and prints summaries
- Cleans data (handles 'unknown', drops 'duration' as recommended)
- Builds preprocessing pipeline (impute numeric/categorical, scale numeric, one-hot encode categorical)
- Trains a DecisionTreeClassifier with GridSearchCV for hyperparameter tuning
- Evaluates on a held-out test set: accuracy, precision, recall, f1, ROC AUC, confusion matrix, ROC curve
- Plots top feature importances and the learned tree (limited depth for readability)
- Saves model (joblib) and figures to ./outputs/

Usage:
    python decision_tree_bank_marketing.py
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)
import joblib

sns.set(style="whitegrid", context="talk")

OUTPUT_DIR = "outputs"
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

RANDOM_STATE = 42


def load_data():
    """
    Load the UCI Bank Marketing 'bank-additional-full.csv' file directly from UCI.
    """
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank-additional/bank-additional-full.csv"
    print("Loading data from:", url)
    df = pd.read_csv(url, sep=";")
    return df


def quick_eda(df):
    """Print basic dataset info and class balance, and save a few quick plots."""
    print("\nDataset shape:", df.shape)
    print("\nColumns and dtypes:")
    print(df.dtypes)
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))
    print("\nTarget distribution (y):")
    print(df["y"].value_counts(normalize=False))
    print("\nTarget distribution (proportions):")
    print(df["y"].value_counts(normalize=True))

    # Save simple visualizations
    plt.figure(figsize=(6, 4))
    sns.countplot(x="y", data=df, order=["no", "yes"])
    plt.title("Target distribution (y)")
    plt.savefig(os.path.join(FIG_DIR, "target_distribution.png"))
    plt.close()

    # Age distribution
    if "age" in df.columns:
        plt.figure(figsize=(8, 4))
        sns.histplot(df["age"], bins=30, kde=True)
        plt.title("Age distribution")
        plt.savefig(os.path.join(FIG_DIR, "age_distribution.png"))
        plt.close()


def preprocess_features(df):
    """
    Prepare features and labels:
    - Map target 'y' to binary 0/1
    - Replace 'unknown' with NaN (for categorical imputation)
    - Drop 'duration' per dataset recommendation (it is not known at prediction time)
    - Split into X, y and train/test sets
    - Build a
