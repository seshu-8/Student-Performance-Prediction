"""
src/train_model.py
------------------
Trains Random Forest, Gradient Boost, and Logistic Regression classifiers.
Saves best model to models/ directory.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)

from generate_data import generate_dataset
from preprocess import encode_and_split


def train_all_models(X_train, X_test, y_train, y_test, label_names=("Fail", "Pass")):
    """Train 3 classifiers and return results dict."""

    classifiers = {
        "Random Forest":  RandomForestClassifier(n_estimators=150, random_state=42),
        "Gradient Boost": GradientBoostingClassifier(n_estimators=100, random_state=42),
        "Logistic Reg":   LogisticRegression(max_iter=1000, random_state=42),
    }

    results = {}

    for name, clf in classifiers.items():
        if name == "Logistic Reg":
            pipeline = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        else:
            pipeline = Pipeline([("clf", clf)])

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        acc  = accuracy_score(y_test, y_pred)
        auc  = roc_auc_score(y_test, y_prob)
        rep  = classification_report(y_test, y_pred, target_names=label_names)
        cm   = confusion_matrix(y_test, y_pred)

        results[name] = {
            "pipeline":  pipeline,
            "accuracy":  acc,
            "roc_auc":   auc,
            "report":    rep,
            "cm":        cm,
            "y_pred":    y_pred,
            "y_test":    y_test,
        }

        print(f"\n{'='*40}")
        print(f"Model: {name}")
        print(f"  Accuracy : {acc*100:.2f}%")
        print(f"  ROC-AUC  : {auc:.4f}")
        print(rep)

    return results


def save_best_model(results, encoders, features, output_dir="models"):
    """Save the best model + encoders to disk."""
    os.makedirs(output_dir, exist_ok=True)

    best_name = max(results, key=lambda k: results[k]["accuracy"])
    best      = results[best_name]

    artifacts = {
        "model_name":    best_name,
        "pipeline":      best["pipeline"],
        "encoders":      encoders,
        "features":      features,
        "accuracy":      best["accuracy"],
        "roc_auc":       best["roc_auc"],
    }

    path = os.path.join(output_dir, "best_model.pkl")
    with open(path, "wb") as f:
        pickle.dump(artifacts, f)

    print(f"\n✅ Best model saved → {path}")
    print(f"   Model   : {best_name}")
    print(f"   Accuracy: {best['accuracy']*100:.2f}%")
    return path


if __name__ == "__main__":
    df                                           = generate_dataset(500, 42)
    X_train, X_test, y_train, y_test, enc, feats = encode_and_split(df)
    results                                      = train_all_models(X_train, X_test, y_train, y_test,
                                                                    label_names=enc["result"].classes_)
    save_best_model(results, enc, feats)
