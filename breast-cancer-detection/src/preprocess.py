"""
preprocess.py
-------------
Data loading and preprocessing pipeline for breast cancer classification.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data():
    """Load the Wisconsin Breast Cancer Diagnostic Dataset."""
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="label")
    print(f"[INFO] Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
    return X, y


def preprocess(X, y, test_size=0.2, val_size=0.1, random_state=42):
    """
    Split and scale data into train, validation, and test sets.

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test (np.ndarray)
    """
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Train/val split
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_size, random_state=random_state, stratify=y_train
    )

    # Feature scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    print(f"[INFO] Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    return X_train, X_val, X_test, y_train.values, y_val.values, y_test.values


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = preprocess(X, y)
