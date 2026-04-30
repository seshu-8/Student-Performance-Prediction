"""
src/preprocess.py
-----------------
Handles encoding, feature selection, train/test splitting.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


FEATURES = [
    "study_hours", "attendance_pct", "prev_marks",
    "sleep_hours", "extra_class", "internet_hours",
    "part_time_job", "family_income_enc",
    "gender_enc", "location_enc"
]


def encode_and_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """
    Encode categorical columns and split into train/test.

    Returns
    -------
    X_train, X_test, y_train, y_test, encoders dict, feature list
    """
    df = df.copy()

    encoders = {
        "family_income": LabelEncoder().fit(df["family_income"]),
        "gender":        LabelEncoder().fit(df["gender"]),
        "location":      LabelEncoder().fit(df["location"]),
        "result":        LabelEncoder().fit(df["result"]),
    }

    df["family_income_enc"] = encoders["family_income"].transform(df["family_income"])
    df["gender_enc"]        = encoders["gender"].transform(df["gender"])
    df["location_enc"]      = encoders["location"].transform(df["location"])

    X = df[FEATURES]
    y = encoders["result"].transform(df["result"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, encoders, FEATURES


def scale_features(X_train, X_test):
    """Standard scale features — used for Logistic Regression."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    return X_train_s, X_test_s, scaler
