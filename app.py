import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0d0f1a;
    color: #e8eaf0;
}
[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #12152a 0%, #0d0f1a 100%);
    border-right: 1px solid #1e2240;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #7c83ff; font-family: 'Space Mono', monospace; }
.main .block-container { background-color: #0d0f1a; padding: 2rem 2.5rem; }
.hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 2.4rem; font-weight: 700;
    background: linear-gradient(90deg, #7c83ff 0%, #c084fc 50%, #f472b6 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    line-height: 1.2; margin-bottom: 0.3rem;
}
.hero-sub { color: #6b7280; font-size: 1rem; font-weight: 300; letter-spacing: 0.08em; text-transform: uppercase; }
.metric-card {
    background: linear-gradient(135deg, #161929 0%, #1a1f38 100%);
    border: 1px solid #2a2f52; border-radius: 14px;
    padding: 1.4rem 1.6rem; text-align: center; transition: border-color 0.2s;
}
.metric-card:hover { border-color: #7c83ff; }
.metric-value { font-family: 'Space Mono', monospace; font-size: 2.2rem; font-weight: 700; color: #7c83ff; }
.metric-label { font-size: 0.75rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.1em; margin-top: 0.2rem; }
.section-header {
    font-family: 'Space Mono', monospace; font-size: 1.1rem; color: #c084fc;
    border-left: 3px solid #7c83ff; padding-left: 0.8rem;
    margin: 1.5rem 0 1rem 0; text-transform: uppercase; letter-spacing: 0.05em;
}
.pred-pass {
    background: linear-gradient(135deg, #0d2a1a, #0f3320); border: 1px solid #22c55e;
    border-radius: 12px; padding: 1.2rem 1.6rem;
    font-family: 'Space Mono', monospace; color: #4ade80; font-size: 1.5rem; text-align: center;
}
.pred-fail {
    background: linear-gradient(135deg, #2a0d0d, #331010); border: 1px solid #ef4444;
    border-radius: 12px; padding: 1.2rem 1.6rem;
    font-family: 'Space Mono', monospace; color: #f87171; font-size: 1.5rem; text-align: center;
}
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
[data-baseweb="tab-list"] {
    background-color: #12152a; border-radius: 10px; border: 1px solid #1e2240; gap: 4px; padding: 4px;
}
[data-baseweb="tab"] { color: #6b7280 !important; font-family: 'Space Mono', monospace; font-size: 0.8rem; }
[aria-selected="true"] { background: #1e2240 !important; color: #7c83ff !important; border-radius: 7px; }
.stButton > button {
    background: linear-gradient(90deg, #7c83ff, #c084fc); color: white; border: none;
    border-radius: 8px; font-family: 'Space Mono', monospace; font-weight: 700;
    font-size: 0.85rem; padding: 0.6rem 1.6rem; transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }
hr { border-color: #1e2240; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  MATPLOTLIB THEME
# ─────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#12152a", "axes.facecolor": "#12152a",
    "axes.edgecolor": "#2a2f52", "axes.labelcolor": "#a0aec0",
    "axes.titlecolor": "#e8eaf0", "xtick.color": "#6b7280",
    "ytick.color": "#6b7280", "text.color": "#e8eaf0",
    "grid.color": "#1e2240", "grid.linewidth": 0.6,
    "legend.facecolor": "#161929", "legend.edgecolor": "#2a2f52",
    "figure.autolayout": True,
})
ACCENT  = "#7c83ff"
ACCENT2 = "#c084fc"
ACCENT3 = "#f472b6"
GREEN   = "#4ade80"
RED     = "#f87171"
PALETTE = [ACCENT, ACCENT2, ACCENT3, GREEN, RED, "#60a5fa", "#fb923c"]

# ─────────────────────────────────────────
#  DATA GENERATION
# ─────────────────────────────────────────
@st.cache_data
def generate_dataset(n=500, seed=42):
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

    score = (
        0.35 * study_hours * 5 + 0.25 * prev_marks + 0.15 * attendance
        + 0.05 * sleep_hours * 5 + 0.08 * extra_class * 20
        - 0.05 * internet_hours * 3 - 0.04 * part_time_job * 15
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
        "study_hours": np.round(study_hours, 1), "attendance_pct": np.round(attendance, 1),
        "prev_marks": np.round(prev_marks, 1), "sleep_hours": np.round(sleep_hours, 1),
        "extra_class": extra_class, "internet_hours": np.round(internet_hours, 1),
        "part_time_job": part_time_job, "family_income": family_income,
        "gender": gender, "location": location,
        "final_score": np.round(score, 2), "grade": grade, "result": result,
    })
    return df

# ─────────────────────────────────────────
#  MODEL TRAINING
# ─────────────────────────────────────────
@st.cache_resource
def train_models(df):
    le_income   = LabelEncoder().fit(df["family_income"])
    le_gender   = LabelEncoder().fit(df["gender"])
    le_location = LabelEncoder().fit(df["location"])
    le_result   = LabelEncoder().fit(df["result"])

    X = df.copy()
    X["family_income_enc"] = le_income.transform(X["family_income"])
    X["gender_enc"]        = le_gender.transform(X["gender"])
    X["location_enc"]      = le_location.transform(X["location"])

    features = [
        "study_hours", "attendance_pct", "prev_marks", "sleep_hours",
        "extra_class", "internet_hours", "part_time_job",
        "family_income_enc", "gender_enc", "location_enc"
    ]
    X = X[features]
    y = le_result.transform(df["result"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Random Forest":  RandomForestClassifier(n_estimators=150, random_state=42),
        "Gradient Boost": GradientBoostingClassifier(n_estimators=100, random_state=42),
        "Logistic Reg":   LogisticRegression(max_iter=1000, random_state=42),
    }

    scaler  = StandardScaler()
    results = {}

    for name, model in models.items():
        pipeline = Pipeline([("scaler", scaler), ("clf", model)]) if name == "Logistic Reg" \
                   else Pipeline([("clf", model)])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        results[name] = {
            "pipeline": pipeline, "accuracy": accuracy_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_prob),
            "report": classification_report(y_test, y_pred, target_names=le_result.classes_),
            "cm": confusion_matrix(y_test, y_pred),
            "y_test": y_test, "y_pred": y_pred,
        }

    best_name = max(results, key=lambda k: results[k]["accuracy"])
    return results, features, le_income, le_gender, le_location, le_result, best_name

# ─────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 SPP System")
    st.markdown("---")
    st.markdown("### Navigation")
    page = st.radio(
        "Go to",
        ["🏠 Overview", "📊 Data Explorer", "🤖 Model Arena", "🔮 Predict Student", "💡 Insights"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    n_students = st.slider("Dataset Size", 200, 1000, 500, 50)
    seed_val   = st.number_input("Random Seed", value=42, step=1)
    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.75rem;color:#4b5563;'>Built for placement portfolios<br>Data: Synthetic / Simulated</div>",
        unsafe_allow_html=True
    )

# ─────────────────────────────────────────
#  LOAD DATA + MODELS
# ─────────────────────────────────────────
df = generate_dataset(n=n_students, seed=int(seed_val))
model_results, features, le_income, le_gender, le_location, le_result, best_model_name = train_models(df)

# ═══════════════════════════════════════════════════════
#  PAGE 1 — OVERVIEW
# ═══════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.markdown('<div class="hero-title">Student Performance<br>Prediction System</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">ML-Powered Academic Analytics Dashboard</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    pass_pct  = (df["result"] == "Pass").mean() * 100
    avg_score = df["final_score"].mean()
    avg_study = df["study_hours"].mean()
    best_acc  = model_results[best_model_name]["accuracy"] * 100

    c1, c2, c3, c4, c5 = st.columns(5)
    kpis = [
        (f"{len(df)}", "Total Students"),
        (f"{pass_pct:.1f}%", "Pass Rate"),
        (f"{avg_score:.1f}", "Avg Score"),
        (f"{avg_study:.1f}h", "Avg Study / Day"),
        (f"{best_acc:.1f}%", "Best Model Acc"),
    ]
    for col, (val, lbl) in zip([c1, c2, c3, c4, c5], kpis):
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{val}</div>
            <div class="metric-label">{lbl}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-header">Grade Distribution</div>', unsafe_allow_html=True)
        grade_counts = df["grade"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        bars = ax.bar(grade_counts.index, grade_counts.values, color=PALETTE[:len(grade_counts)], width=0.55, zorder=3)
        ax.bar_label(bars, fmt="%d", padding=4, color="#e8eaf0", fontsize=10)
        ax.set_xlabel("Grade"); ax.set_ylabel("Count")
        ax.set_title("Students per Grade", fontsize=11, pad=10)
        ax.yaxis.grid(True); ax.set_axisbelow(True)
        st.pyplot(fig); plt.close()

    with col_b:
        st.markdown('<div class="section-header">Score Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        ax.hist(df["final_score"], bins=30, color=ACCENT, alpha=0.85, edgecolor="#0d0f1a", zorder=3)
        ax.axvline(avg_score, color=ACCENT3, linestyle="--", linewidth=1.5, label=f"Mean {avg_score:.1f}")
        ax.axvline(50, color=RED, linestyle=":", linewidth=1.5, label="Pass Line (50)")
        ax.set_xlabel("Final Score"); ax.set_ylabel("Frequency")
        ax.set_title("Final Score Histogram", fontsize=11, pad=10)
        ax.legend(fontsize=9); ax.yaxis.grid(True); ax.set_axisbelow(True)
        st.pyplot(fig); plt.close()

    col_c, col_d = st.columns([1, 2])
    with col_c:
        st.markdown('<div class="section-header">Pass vs Fail</div>', unsafe_allow_html=True)
        pf = df["result"].value_counts()
        fig, ax = plt.subplots(figsize=(4, 4))
        wedges, texts, autotexts = ax.pie(
            pf.values, labels=pf.index, colors=[GREEN, RED],
            autopct="%1.1f%%", startangle=90,
            wedgeprops={"edgecolor": "#0d0f1a", "linewidth": 2},
            textprops={"color": "#e8eaf0", "fontsize": 11}
        )
        for at in autotexts: at.set_color("#0d0f1a"); at.set_fontweight("bold")
        ax.set_title("Result Split", fontsize=11, pad=10)
        st.pyplot(fig); plt.close()

    with col_d:
        st.markdown('<div class="section-header">Avg Score by Grade & Gender</div>', unsafe_allow_html=True)
        pivot = df.groupby(["grade", "gender"])["final_score"].mean().unstack()
        fig, ax = plt.subplots(figsize=(6.5, 4))
        x = np.arange(len(pivot.index)); w = 0.35
        for i, (col_name, color) in enumerate(zip(pivot.columns, [ACCENT, ACCENT2])):
            ax.bar(x + i * w, pivot[col_name], width=w, color=color, label=col_name, edgecolor="#0d0f1a", zorder=3)
        ax.set_xticks(x + w / 2); ax.set_xticklabels(pivot.index)
        ax.set_xlabel("Grade"); ax.set_ylabel("Avg Score")
        ax.set_title("Score by Grade & Gender", fontsize=11, pad=10)
        ax.legend(fontsize=9); ax.yaxis.grid(True); ax.set_axisbelow(True)
        st.pyplot(fig); plt.close()

# ═══════════════════════════════════════════════════════
#  PAGE 2 — DATA EXPLORER
# ═══════════════════════════════════════════════════════
elif page == "📊 Data Explorer":
    st.markdown('<div class="hero-title">Data Explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Explore, filter, and understand the dataset</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1: sel_gender = st.multiselect("Gender", df["gender"].unique(), default=list(df["gender"].unique()))
    with col2: sel_income = st.multiselect("Family Income", df["family_income"].unique(), default=list(df["family_income"].unique()))
    with col3: sel_result = st.multiselect("Result", df["result"].unique(), default=list(df["result"].unique()))

    filt = df[df["gender"].isin(sel_gender) & df["family_income"].isin(sel_income) & df["result"].isin(sel_result)]
    st.markdown(f'<div class="section-header">Filtered Dataset — {len(filt)} records</div>', unsafe_allow_html=True)
    st.dataframe(filt.head(100), use_container_width=True, height=280)
    st.markdown("---")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-header">Correlation Heatmap</div>', unsafe_allow_html=True)
        num_cols = ["study_hours", "attendance_pct", "prev_marks", "sleep_hours", "internet_hours", "final_score"]
        corr = df[num_cols].corr()
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                    cmap=sns.diverging_palette(240, 10, as_cmap=True),
                    linewidths=0.5, linecolor="#0d0f1a", ax=ax, annot_kws={"size": 9})
        ax.set_title("Feature Correlations", fontsize=11, pad=10)
        st.pyplot(fig); plt.close()

    with col_b:
        st.markdown('<div class="section-header">Study Hours vs Final Score</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        colors = df["result"].map({"Pass": GREEN, "Fail": RED})
        ax.scatter(df["study_hours"], df["final_score"], c=colors, alpha=0.55, s=22, edgecolors="none")
        m, b = np.polyfit(df["study_hours"], df["final_score"], 1)
        xs = np.linspace(df["study_hours"].min(), df["study_hours"].max(), 100)
        ax.plot(xs, m * xs + b, color=ACCENT, linewidth=2, linestyle="--")
        ax.set_xlabel("Study Hours / Day"); ax.set_ylabel("Final Score")
        ax.set_title("Study Hours vs Score", fontsize=11, pad=10)
        pass_patch = mpatches.Patch(color=GREEN, label="Pass")
        fail_patch = mpatches.Patch(color=RED, label="Fail")
        ax.legend(handles=[pass_patch, fail_patch], fontsize=9)
        ax.yaxis.grid(True); ax.set_axisbelow(True)
        st.pyplot(fig); plt.close()

    st.markdown('<div class="section-header">Feature Distribution by Result</div>', unsafe_allow_html=True)
    feat_choice = st.selectbox("Select Feature", ["study_hours", "attendance_pct", "prev_marks", "sleep_hours", "internet_hours"])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    groups = [df[df["result"] == r][feat_choice].values for r in ["Pass", "Fail"]]
    bp = ax.boxplot(groups, patch_artist=True, widths=0.4, medianprops={"color": "#0d0f1a", "linewidth": 2.5})
    for patch, color in zip(bp["boxes"], [GREEN, RED]): patch.set_facecolor(color); patch.set_alpha(0.75)
    ax.set_xticks([1, 2]); ax.set_xticklabels(["Pass", "Fail"])
    ax.set_ylabel(feat_choice.replace("_", " ").title())
    ax.set_title(f"{feat_choice.replace('_', ' ').title()} — Pass vs Fail", fontsize=11, pad=10)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    st.pyplot(fig); plt.close()

    st.markdown('<div class="section-header">Descriptive Statistics</div>', unsafe_allow_html=True)
    st.dataframe(filt.describe().round(2), use_container_width=True)

# ═══════════════════════════════════════════════════════
#  PAGE 3 — MODEL ARENA
# ═══════════════════════════════════════════════════════
elif page == "🤖 Model Arena":
    st.markdown('<div class="hero-title">Model Arena</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Compare classifiers head-to-head</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown('<div class="section-header">Performance Comparison</div>', unsafe_allow_html=True)
    comp_data = {"Model": [], "Accuracy (%)": [], "ROC-AUC": [], "Champion": []}
    for name, res in model_results.items():
        comp_data["Model"].append(name)
        comp_data["Accuracy (%)"].append(round(res["accuracy"] * 100, 2))
        comp_data["ROC-AUC"].append(round(res["roc_auc"], 4))
        comp_data["Champion"].append("🏆" if name == best_model_name else "")
    comp_df = pd.DataFrame(comp_data).sort_values("Accuracy (%)", ascending=False)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-header">Accuracy Comparison</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 3.5))
        names = list(model_results.keys())
        accs  = [model_results[n]["accuracy"] * 100 for n in names]
        colors_ = [GREEN if n == best_model_name else ACCENT for n in names]
        bars = ax.barh(names, accs, color=colors_, height=0.45)
        ax.bar_label(bars, fmt="%.1f%%", padding=4, color="#e8eaf0", fontsize=10)
        ax.set_xlim(0, 105); ax.set_xlabel("Accuracy (%)")
        ax.set_title("Model Accuracy", fontsize=11, pad=10)
        ax.xaxis.grid(True); ax.set_axisbelow(True)
        st.pyplot(fig); plt.close()

    with col_b:
        st.markdown('<div class="section-header">ROC-AUC Comparison</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 3.5))
        aucs   = [model_results[n]["roc_auc"] for n in names]
        colors_ = [GREEN if n == best_model_name else ACCENT2 for n in names]
        bars = ax.barh(names, aucs, color=colors_, height=0.45)
        ax.bar_label(bars, fmt="%.4f", padding=4, color="#e8eaf0", fontsize=10)
        ax.set_xlim(0, 1.1); ax.set_xlabel("ROC-AUC")
        ax.set_title("ROC-AUC Score", fontsize=11, pad=10)
        ax.xaxis.grid(True); ax.set_axisbelow(True)
        st.pyplot(fig); plt.close()

    st.markdown('<div class="section-header">Confusion Matrices</div>', unsafe_allow_html=True)
    cols = st.columns(3)
    for col, (name, res) in zip(cols, model_results.items()):
        with col:
            fig, ax = plt.subplots(figsize=(3.8, 3.2))
            cm = res["cm"]
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Fail", "Pass"])
            ax.set_yticks([0, 1]); ax.set_yticklabels(["Fail", "Pass"])
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            ax.set_title(name, fontsize=10, pad=8)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "#e8eaf0",
                            fontsize=14, fontweight="bold")
            st.pyplot(fig); plt.close()

    st.markdown('<div class="section-header">Feature Importance — Random Forest</div>', unsafe_allow_html=True)
    rf_model    = model_results["Random Forest"]["pipeline"].named_steps["clf"]
    importances = rf_model.feature_importances_
    fi_df = pd.DataFrame({"Feature": features, "Importance": importances}).sort_values("Importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(fi_df["Feature"], fi_df["Importance"], color=ACCENT, height=0.55)
    ax.bar_label(bars, fmt="%.3f", padding=4, color="#e8eaf0", fontsize=9)
    ax.set_xlabel("Importance")
    ax.set_title("Which features matter most?", fontsize=11, pad=10)
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    st.pyplot(fig); plt.close()

    st.markdown('<div class="section-header">Classification Report — ' + best_model_name + '</div>', unsafe_allow_html=True)
    st.code(model_results[best_model_name]["report"], language="text")

# ═══════════════════════════════════════════════════════
#  PAGE 4 — PREDICT STUDENT
# ═══════════════════════════════════════════════════════
elif page == "🔮 Predict Student":
    st.markdown('<div class="hero-title">Predict Student</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Enter student profile → get instant prediction</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    sel_model = st.selectbox("Choose Model", list(model_results.keys()),
                              index=list(model_results.keys()).index(best_model_name))
    st.markdown('<div class="section-header">Student Profile</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        study_h  = st.slider("Study Hours / Day", 0.0, 14.0, 5.0, 0.5)
        attend   = st.slider("Attendance (%)", 30.0, 100.0, 75.0, 1.0)
        prev_m   = st.slider("Previous Marks", 0.0, 100.0, 65.0, 1.0)
    with col2:
        sleep_h  = st.slider("Sleep Hours / Day", 4.0, 10.0, 7.0, 0.5)
        internet = st.slider("Internet Hours / Day", 0.0, 10.0, 3.0, 0.5)
        extra    = st.selectbox("Extra Classes?", [0, 1], format_func=lambda x: "Yes" if x else "No")
    with col3:
        part_job   = st.selectbox("Part-time Job?", [0, 1], format_func=lambda x: "Yes" if x else "No")
        f_income   = st.selectbox("Family Income", ["Low", "Medium", "High"])
        gender_s   = st.selectbox("Gender", ["Male", "Female"])
        location_s = st.selectbox("Location", ["Urban", "Rural"])

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("⚡ Predict Performance")

    if predict_btn:
        income_enc   = le_income.transform([f_income])[0]
        gender_enc   = le_gender.transform([gender_s])[0]
        location_enc = le_location.transform([location_s])[0]

        input_data = pd.DataFrame([[
            study_h, attend, prev_m, sleep_h, extra,
            internet, part_job, income_enc, gender_enc, location_enc
        ]], columns=features)

        pipeline  = model_results[sel_model]["pipeline"]
        pred      = pipeline.predict(input_data)[0]
        prob      = pipeline.predict_proba(input_data)[0]
        label     = le_result.inverse_transform([pred])[0]
        pass_prob = prob[le_result.transform(["Pass"])[0]] * 100
        fail_prob = 100 - pass_prob

        col_res, col_meter = st.columns([1, 1])
        with col_res:
            if label == "Pass":
                st.markdown(f"""<div class="pred-pass">✅ PREDICTED: PASS<br>
                    <span style="font-size:1rem;color:#86efac">Confidence: {pass_prob:.1f}%</span></div>""",
                    unsafe_allow_html=True)
            else:
                st.markdown(f"""<div class="pred-fail">❌ PREDICTED: FAIL<br>
                    <span style="font-size:1rem;color:#fca5a5">Pass Probability: {pass_prob:.1f}%</span></div>""",
                    unsafe_allow_html=True)

        with col_meter:
            fig, ax = plt.subplots(figsize=(5, 2.5))
            ax.barh(["Probability"], [pass_prob], color=GREEN, height=0.45)
            ax.barh(["Probability"], [fail_prob], left=[pass_prob], color=RED, height=0.45)
            ax.set_xlim(0, 100); ax.set_xlabel("Probability (%)")
            ax.set_title("Pass vs Fail Probability", fontsize=10, pad=8)
            pass_patch = mpatches.Patch(color=GREEN, label=f"Pass {pass_prob:.1f}%")
            fail_patch = mpatches.Patch(color=RED, label=f"Fail {fail_prob:.1f}%")
            ax.legend(handles=[pass_patch, fail_patch], fontsize=9, loc="lower right")
            st.pyplot(fig); plt.close()

        st.markdown('<div class="section-header">Personalised Recommendations</div>', unsafe_allow_html=True)
        tips = []
        if study_h < 4:   tips.append("📚 Increase daily study time to at least 4–6 hours.")
        if attend < 70:   tips.append("🏫 Attendance below 70% — attend more classes to stay on track.")
        if prev_m < 55:   tips.append("📝 Previous marks are low — focus on weak subjects.")
        if internet > 5:  tips.append("📵 Reduce internet usage — excessive screen time hurts focus.")
        if sleep_h < 6:   tips.append("😴 Sleep at least 7 hours — fatigue degrades retention.")
        if extra == 0:    tips.append("🎓 Consider joining extra coaching or study groups.")
        if not tips:      tips.append("✨ Strong profile! Maintain consistency and you're on track.")
        for t in tips: st.info(t)

# ═══════════════════════════════════════════════════════
#  PAGE 5 — INSIGHTS
# ═══════════════════════════════════════════════════════
elif page == "💡 Insights":
    st.markdown('<div class="hero-title">Insights</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Patterns, trends, and analytical deep-dives</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📈 Trends", "🏘 Demographics", "🔬 Deep Dive"])

    with tab1:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown('<div class="section-header">Attendance vs Score</div>', unsafe_allow_html=True)
            bins = pd.cut(df["attendance_pct"], bins=[0,50,60,70,80,90,100])
            grp  = df.groupby(bins, observed=True)["final_score"].mean()
            fig, ax = plt.subplots(figsize=(5.5, 4))
            ax.plot(range(len(grp)), grp.values, marker="o", color=ACCENT, linewidth=2.5, markersize=8)
            ax.fill_between(range(len(grp)), grp.values, alpha=0.15, color=ACCENT)
            ax.set_xticks(range(len(grp))); ax.set_xticklabels([str(i) for i in grp.index], rotation=20, fontsize=8)
            ax.set_ylabel("Avg Final Score")
            ax.set_title("Avg Score by Attendance Bucket", fontsize=11, pad=10)
            ax.yaxis.grid(True); ax.set_axisbelow(True)
            st.pyplot(fig); plt.close()

        with col_b:
            st.markdown('<div class="section-header">Study Hours vs Pass Rate</div>', unsafe_allow_html=True)
            df["study_bin"] = pd.cut(df["study_hours"], bins=[0,2,4,6,8,10,14], labels=["0-2","2-4","4-6","6-8","8-10","10+"])
            pass_rate = df.groupby("study_bin", observed=True)["result"].apply(lambda x: (x=="Pass").mean()*100)
            fig, ax = plt.subplots(figsize=(5.5, 4))
            ax.bar(pass_rate.index.astype(str), pass_rate.values, color=PALETTE[:len(pass_rate)], width=0.55, zorder=3)
            ax.set_xlabel("Study Hours / Day"); ax.set_ylabel("Pass Rate (%)")
            ax.set_title("Pass Rate by Study Hours", fontsize=11, pad=10)
            ax.axhline(50, color=RED, linestyle="--", linewidth=1.5, alpha=0.7, label="50%")
            ax.legend(fontsize=9); ax.yaxis.grid(True); ax.set_axisbelow(True)
            st.pyplot(fig); plt.close()

    with tab2:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown('<div class="section-header">Pass Rate by Family Income</div>', unsafe_allow_html=True)
            pr_income = df.groupby("family_income")["result"].apply(
                lambda x: (x=="Pass").mean()*100).reindex(["Low","Medium","High"])
            fig, ax = plt.subplots(figsize=(5, 3.8))
            bars = ax.bar(pr_income.index, pr_income.values, color=[RED, ACCENT, GREEN], width=0.5, zorder=3)
            ax.bar_label(bars, fmt="%.1f%%", padding=4, color="#e8eaf0", fontsize=10)
            ax.set_ylabel("Pass Rate (%)"); ax.set_title("Income vs Pass Rate", fontsize=11, pad=10)
            ax.yaxis.grid(True); ax.set_axisbelow(True)
            st.pyplot(fig); plt.close()

        with col_b:
            st.markdown('<div class="section-header">Urban vs Rural Scores</div>', unsafe_allow_html=True)
            loc_data = [df[df["location"] == l]["final_score"].values for l in ["Urban", "Rural"]]
            fig, ax = plt.subplots(figsize=(5, 3.8))
            vp = ax.violinplot(loc_data, showmedians=True, widths=0.6)
            for i, body in enumerate(vp["bodies"]): body.set_facecolor([ACCENT, ACCENT2][i]); body.set_alpha(0.7)
            vp["cmedians"].set_color(GREEN); vp["cmedians"].set_linewidth(2)
            ax.set_xticks([1, 2]); ax.set_xticklabels(["Urban", "Rural"])
            ax.set_ylabel("Final Score"); ax.set_title("Score Distribution by Location", fontsize=11, pad=10)
            ax.yaxis.grid(True); ax.set_axisbelow(True)
            st.pyplot(fig); plt.close()

        st.markdown('<div class="section-header">Grade Breakdown by Income Level</div>', unsafe_allow_html=True)
        grade_income = df.groupby(["family_income","grade"]).size().unstack(fill_value=0)
        grade_income = grade_income.reindex(["Low","Medium","High"])
        fig, ax = plt.subplots(figsize=(8, 4))
        bottoms = np.zeros(3)
        for g, color in zip(["A","B","C","D","F"], PALETTE):
            if g in grade_income.columns:
                vals = grade_income[g].values
                ax.bar(grade_income.index, vals, bottom=bottoms, color=color, label=g, zorder=3)
                bottoms += vals
        ax.set_xlabel("Family Income"); ax.set_ylabel("Count")
        ax.set_title("Grade Distribution by Family Income", fontsize=11, pad=10)
        ax.legend(title="Grade", fontsize=9); ax.yaxis.grid(True); ax.set_axisbelow(True)
        st.pyplot(fig); plt.close()

    with tab3:
        st.markdown('<div class="section-header">Pair Plot — Key Numeric Features</div>', unsafe_allow_html=True)
        pair_cols = ["study_hours", "attendance_pct", "prev_marks", "final_score"]
        pair_df   = df[pair_cols + ["result"]].copy()
        fig, axes = plt.subplots(4, 4, figsize=(11, 11))
        for i, col_i in enumerate(pair_cols):
            for j, col_j in enumerate(pair_cols):
                ax = axes[i][j]
                if i == j:
                    for res, color in [("Pass", GREEN), ("Fail", RED)]:
                        sub = pair_df[pair_df["result"] == res][col_i]
                        ax.hist(sub, bins=20, color=color, alpha=0.6, density=True)
                else:
                    for res, color in [("Pass", GREEN), ("Fail", RED)]:
                        sub = pair_df[pair_df["result"] == res]
                        ax.scatter(sub[col_j], sub[col_i], c=color, s=6, alpha=0.4)
                if i == 3: ax.set_xlabel(col_j.replace("_"," "), fontsize=7)
                if j == 0: ax.set_ylabel(col_i.replace("_"," "), fontsize=7)
                ax.tick_params(labelsize=6)
        fig.suptitle("Pair Plot — Pass (green) vs Fail (red)", fontsize=12, y=1.01)
        fig.tight_layout()
        st.pyplot(fig); plt.close()

        st.markdown('<div class="section-header">Top 10 At-Risk Students (Lowest Scores)</div>', unsafe_allow_html=True)
        at_risk = df.nsmallest(10, "final_score")[
            ["study_hours","attendance_pct","prev_marks","final_score","grade","result"]
        ].reset_index(drop=True)
        st.dataframe(at_risk, use_container_width=True, hide_index=True)
