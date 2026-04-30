"""
src/predict.py
--------------
Load saved model and predict on new student data.
"""

import pickle
import pandas as pd
import numpy as np


def load_model(path: str = "models/best_model.pkl") -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def predict_student(
    artifacts: dict,
    study_hours: float,
    attendance_pct: float,
    prev_marks: float,
    sleep_hours: float,
    extra_class: int,
    internet_hours: float,
    part_time_job: int,
    family_income: str,
    gender: str,
    location: str,
) -> dict:
    """
    Predict Pass/Fail for a single student.

    Returns dict with label, probability, and confidence.
    """
    enc = artifacts["encoders"]

    income_enc   = enc["family_income"].transform([family_income])[0]
    gender_enc   = enc["gender"].transform([gender])[0]
    location_enc = enc["location"].transform([location])[0]

    row = pd.DataFrame([[
        study_hours, attendance_pct, prev_marks, sleep_hours,
        extra_class, internet_hours, part_time_job,
        income_enc, gender_enc, location_enc
    ]], columns=artifacts["features"])

    pipeline  = artifacts["pipeline"]
    pred      = pipeline.predict(row)[0]
    proba     = pipeline.predict_proba(row)[0]

    label     = enc["result"].inverse_transform([pred])[0]
    pass_idx  = list(enc["result"].classes_).index("Pass")
    pass_prob = proba[pass_idx] * 100

    return {
        "prediction":    label,
        "pass_prob":     round(pass_prob, 2),
        "fail_prob":     round(100 - pass_prob, 2),
        "model_used":    artifacts["model_name"],
    }


if __name__ == "__main__":
    arts = load_model()

    # Example student
    result = predict_student(
        arts,
        study_hours=6,
        attendance_pct=85,
        prev_marks=72,
        sleep_hours=7,
        extra_class=1,
        internet_hours=2,
        part_time_job=0,
        family_income="Medium",
        gender="Male",
        location="Urban",
    )

    print("\n===== Prediction Result =====")
    for k, v in result.items():
        print(f"  {k}: {v}")
