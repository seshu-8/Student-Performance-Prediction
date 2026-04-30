"""
main.py
-------
CLI entry point for the Student Performance Prediction project.

Usage:
    python main.py generate   → generate dataset
    python main.py train      → train models + save best
    python main.py predict    → predict a sample student
    python main.py dashboard  → launch Streamlit dashboard
"""

import sys
import os

def cmd_generate():
    sys.path.insert(0, "src")
    from generate_data import generate_dataset
    os.makedirs("data", exist_ok=True)
    df = generate_dataset(500, 42)
    df.to_csv("data/students.csv", index=False)
    print(f"✅ Dataset saved → data/students.csv  ({len(df)} rows)")

def cmd_train():
    sys.path.insert(0, "src")
    from generate_data import generate_dataset
    from preprocess import encode_and_split
    from train_model import train_all_models, save_best_model
    df = generate_dataset(500, 42)
    X_train, X_test, y_train, y_test, enc, feats = encode_and_split(df)
    results = train_all_models(X_train, X_test, y_train, y_test, label_names=enc["result"].classes_)
    save_best_model(results, enc, feats)

def cmd_predict():
    sys.path.insert(0, "src")
    if not os.path.exists("models/best_model.pkl"):
        print("⚠️  Model not found. Run: python main.py train")
        return
    from predict import load_model, predict_student
    arts = load_model("models/best_model.pkl")
    result = predict_student(
        arts,
        study_hours=6, attendance_pct=85, prev_marks=72,
        sleep_hours=7, extra_class=1, internet_hours=2,
        part_time_job=0, family_income="Medium",
        gender="Male", location="Urban"
    )
    print("\n===== Prediction Result =====")
    for k, v in result.items():
        print(f"  {k}: {v}")

def cmd_save_images():
    sys.path.insert(0, "src")
    import subprocess
    subprocess.run([sys.executable, "src/save_images.py"])

def cmd_dashboard():
    os.system("streamlit run app.py")

COMMANDS = {
    "generate":     cmd_generate,
    "train":        cmd_train,
    "predict":      cmd_predict,
    "save-images":  cmd_save_images,
    "dashboard":    cmd_dashboard,
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("Usage: python main.py [generate | train | predict | save-images | dashboard]")
        sys.exit(1)
    COMMANDS[sys.argv[1]]()
