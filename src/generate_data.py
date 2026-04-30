"""
src/generate_data.py
--------------------
Generates synthetic student performance dataset and saves to data/students.csv
"""

import numpy as np
import pandas as pd
import os

def generate_dataset(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic student performance dataset.

    Parameters
    ----------
    n    : number of student records
    seed : random seed for reproducibility

    Returns
    -------
    pd.DataFrame
    """
    rng = np.random.default_rng(seed)

    study_hours    = rng.normal(5, 2, n).clip(0, 14)
    attendance     = rng.normal(75, 15, n).clip(30, 100)
    prev_marks     = rng.normal(65, 15, n).clip(0, 100)
    sleep_hours    = rng.normal(7, 1.2, n).clip(4, 10)
    extra_class    = rng.integers(0, 2, n)
    internet_hours = rng.normal(3, 1.5, n).clip(0, 10)
    part_time_job  = rng.integers(0, 2, n)
    family_income  = rng.choice(["Low", "Medium", "High"], n, p=[0.35, 0.45, 0.20])
    gender         = rng.choice(["Male", "Female"], n)
    location       = rng.choice(["Urban", "Rural"], n, p=[0.60, 0.40])

    # Compute synthetic final score
    score = (
        0.35 * study_hours * 5
        + 0.25 * prev_marks
        + 0.15 * attendance
        + 0.05 * sleep_hours * 5
        + 0.08 * extra_class * 20
        - 0.05 * internet_hours * 3
        - 0.04 * part_time_job * 15
        + rng.normal(0, 6, n)
    )
    score = ((score - score.min()) / (score.max() - score.min()) * 100).clip(0, 100)

    def to_grade(s):
        if s >= 85: return "A"
        if s >= 70: return "B"
        if s >= 55: return "C"
        if s >= 40: return "D"
        return "F"

    grade  = np.array([to_grade(s) for s in score])
    result = np.where(score >= 50, "Pass", "Fail")

    df = pd.DataFrame({
        "student_id":     [f"S{str(i+1).zfill(4)}" for i in range(n)],
        "study_hours":    np.round(study_hours, 1),
        "attendance_pct": np.round(attendance, 1),
        "prev_marks":     np.round(prev_marks, 1),
        "sleep_hours":    np.round(sleep_hours, 1),
        "extra_class":    extra_class,
        "internet_hours": np.round(internet_hours, 1),
        "part_time_job":  part_time_job,
        "family_income":  family_income,
        "gender":         gender,
        "location":       location,
        "final_score":    np.round(score, 2),
        "grade":          grade,
        "result":         result,
    })
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_dataset(n=500, seed=42)
    df.to_csv("data/students.csv", index=False)
    print(f"✅ Dataset saved → data/students.csv  ({len(df)} rows)")
    print(df.head())
    print("\nShape:", df.shape)
    print("Pass rate:", round((df["result"] == "Pass").mean() * 100, 1), "%")
