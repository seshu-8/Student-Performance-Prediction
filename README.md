# 🎓 Student Performance Prediction System

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?style=flat-square&logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?style=flat-square&logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

> An end-to-end Machine Learning project that predicts whether a student will Pass or Fail based on academic and lifestyle factors — built for **Data Science / ML / Analytics placements**.

---

## 📸 Dashboard Preview

The dashboard has **5 interactive pages**:

| Page | Description |
|---|---|
| 🏠 Overview | KPI cards, grade charts, score histogram, pass/fail split |
| 📊 Data Explorer | Filter dataset, correlation heatmap, scatter plots, box plots |
| 🤖 Model Arena | Compare 3 ML models — accuracy, ROC-AUC, confusion matrices, feature importance |
| 🔮 Predict Student | Input sliders → instant Pass/Fail prediction + personalised tips |
| 💡 Insights | Attendance trends, income analysis, violin plots, pair plot, at-risk students |

---

## 🧠 Problem Statement

> Given a student's study hours, attendance, previous marks, and lifestyle factors — predict whether they will **Pass or Fail** their exam.

**Real-world use cases:**
- EdTech platforms (BYJU'S, Coursera) identifying at-risk learners
- Schools/colleges for early intervention
- Personalised learning path recommendations
- Dropout prevention systems

---

## 📁 Project Structure

```
Student-Performance-Prediction/
│
├── app.py                    ← Streamlit dashboard (5 pages)
├── main.py                   ← CLI entry point
├── requirements.txt          ← Dependencies
├── README.md
│
├── data/
│   └── students.csv          ← Generated synthetic dataset
│
├── notebooks/
│   ├── EDA.ipynb             ← Exploratory Data Analysis
│   └── Model_Training.ipynb  ← Model training walkthrough
│
├── src/
│   ├── generate_data.py      ← Synthetic data generator
│   ├── preprocess.py         ← Encoding + train/test split
│   ├── train_model.py        ← Train RF, GBM, Logistic Reg
│   └── predict.py            ← Load model + predict
│
├── models/
│   └── best_model.pkl        ← Saved best model (after training)
│
├── outputs/                  ← Prediction outputs / exports
└── images/                   ← EDA charts saved as PNG
```

---

## ⚙️ Tech Stack

| Component | Tool |
|---|---|
| Language | Python 3.10+ |
| Dashboard | Streamlit |
| ML Models | scikit-learn (RF, GBM, LR) |
| Data | NumPy / Pandas (synthetic) |
| Visualisation | Matplotlib, Seaborn |
| Notebooks | Jupyter |

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/Student-Performance-Prediction.git
cd Student-Performance-Prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the dashboard
```bash
streamlit run app.py
```

---

## 🛠 CLI Commands

```bash
# Generate dataset → data/students.csv
python main.py generate

# Train all models + save best → models/best_model.pkl
python main.py train

# Predict a sample student
python main.py predict

# Launch Streamlit dashboard
python main.py dashboard
```

---

## 🔬 Dataset Features

| Feature | Type | Description |
|---|---|---|
| study_hours | float | Hours studied per day |
| attendance_pct | float | Class attendance percentage |
| prev_marks | float | Previous exam marks (0–100) |
| sleep_hours | float | Hours of sleep per night |
| extra_class | int | Attends extra coaching (0/1) |
| internet_hours | float | Hours on internet per day |
| part_time_job | int | Has part-time job (0/1) |
| family_income | str | Low / Medium / High |
| gender | str | Male / Female |
| location | str | Urban / Rural |
| **final_score** | float | **Target variable** (0–100) |
| **result** | str | **Pass / Fail** |
| **grade** | str | **A / B / C / D / F** |

> Dataset is **100% synthetic** — generated using NumPy with realistic distributions. No real student data is used.

---

## 🤖 Models

| Model | Description |
|---|---|
| Random Forest | Ensemble of 150 decision trees |
| Gradient Boosting | Sequential boosted trees (100 estimators) |
| Logistic Regression | Linear classifier with StandardScaler |

**Evaluation Metrics:** Accuracy, ROC-AUC, Precision, Recall, F1, Confusion Matrix

---

## 📊 Key Insights

- Study hours and previous marks are the strongest predictors of performance
- Attendance below 70% significantly increases fail risk
- High internet usage (> 5h/day) negatively correlates with scores
- Higher family income correlates with higher pass rates

---

## 💼 Interview Talking Points

1. **Why synthetic data?** → Real student data is private. Synthetic data with realistic distributions lets us demonstrate the full ML pipeline.
2. **Why Random Forest?** → Handles non-linear relationships, robust to outliers, provides feature importance.
3. **How would you improve this?** → Real data, SHAP values for explainability, time-series tracking per student, deep learning for NLP on student notes.
4. **Production deployment?** → FastAPI backend + Streamlit frontend, Docker container, model versioning with MLflow.

---

## 🤝 Contributing

Pull requests welcome. For major changes, open an issue first.

---

## 📄 License

MIT License — free to use for educational and portfolio purposes.

---

*Built with ❤️ for Data Science placements*
