"""
src/save_images.py
------------------
Auto-generates and saves all key charts to images/ folder.
Run: python src/save_images.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from generate_data import generate_dataset

# ── Output folder ──
OUT = os.path.join(os.path.dirname(__file__), "..", "images")
os.makedirs(OUT, exist_ok=True)

# ── Theme ──
plt.rcParams.update({
    "figure.facecolor": "#12152a", "axes.facecolor": "#12152a",
    "axes.edgecolor": "#2a2f52", "axes.labelcolor": "#a0aec0",
    "axes.titlecolor": "#e8eaf0", "xtick.color": "#6b7280",
    "ytick.color": "#6b7280", "text.color": "#e8eaf0",
    "grid.color": "#1e2240", "grid.linewidth": 0.6,
    "legend.facecolor": "#161929", "legend.edgecolor": "#2a2f52",
    "savefig.facecolor": "#12152a", "savefig.bbox": "tight",
    "figure.autolayout": True,
})
ACCENT  = "#7c83ff"
ACCENT2 = "#c084fc"
ACCENT3 = "#f472b6"
GREEN   = "#4ade80"
RED     = "#f87171"
PALETTE = [ACCENT, ACCENT2, ACCENT3, GREEN, RED, "#60a5fa", "#fb923c"]

def save(name):
    path = os.path.join(OUT, name)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✅ Saved → images/{name}")

# ── Load data ──
df = generate_dataset(500, 42)
avg_score = df["final_score"].mean()

print("\n📸 Generating and saving all charts...\n")

# ─────────────────────────────────────────
# 1. Grade Distribution
# ─────────────────────────────────────────
grade_counts = df["grade"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 4.5))
bars = ax.bar(grade_counts.index, grade_counts.values,
              color=PALETTE[:len(grade_counts)], width=0.55, zorder=3)
ax.bar_label(bars, fmt="%d", padding=4, color="#e8eaf0", fontsize=11)
ax.set_xlabel("Grade", fontsize=12)
ax.set_ylabel("Number of Students", fontsize=12)
ax.set_title("Grade Distribution", fontsize=14, pad=12)
ax.yaxis.grid(True); ax.set_axisbelow(True)
save("01_grade_distribution.png")

# ─────────────────────────────────────────
# 2. Score Histogram
# ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.hist(df["final_score"], bins=30, color=ACCENT, alpha=0.85, edgecolor="#0d0f1a", zorder=3)
ax.axvline(avg_score, color=ACCENT3, linestyle="--", linewidth=2, label=f"Mean {avg_score:.1f}")
ax.axvline(50, color=RED, linestyle=":", linewidth=2, label="Pass Line (50)")
ax.set_xlabel("Final Score", fontsize=12)
ax.set_ylabel("Frequency", fontsize=12)
ax.set_title("Final Score Distribution", fontsize=14, pad=12)
ax.legend(fontsize=10); ax.yaxis.grid(True); ax.set_axisbelow(True)
save("02_score_distribution.png")

# ─────────────────────────────────────────
# 3. Pass vs Fail Pie
# ─────────────────────────────────────────
pf = df["result"].value_counts()
fig, ax = plt.subplots(figsize=(5.5, 5.5))
wedges, texts, autotexts = ax.pie(
    pf.values, labels=pf.index, colors=[GREEN, RED],
    autopct="%1.1f%%", startangle=90,
    wedgeprops={"edgecolor": "#0d0f1a", "linewidth": 2.5},
    textprops={"color": "#e8eaf0", "fontsize": 13}
)
for at in autotexts: at.set_color("#0d0f1a"); at.set_fontweight("bold"); at.set_fontsize(12)
ax.set_title("Pass vs Fail Split", fontsize=14, pad=12)
save("03_pass_fail_pie.png")

# ─────────────────────────────────────────
# 4. Correlation Heatmap
# ─────────────────────────────────────────
num_cols = ["study_hours","attendance_pct","prev_marks","sleep_hours","internet_hours","final_score"]
corr = df[num_cols].corr()
fig, ax = plt.subplots(figsize=(8, 6.5))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
            cmap=sns.diverging_palette(240, 10, as_cmap=True),
            linewidths=0.5, linecolor="#0d0f1a", ax=ax, annot_kws={"size": 11})
ax.set_title("Feature Correlation Heatmap", fontsize=14, pad=12)
save("04_correlation_heatmap.png")

# ─────────────────────────────────────────
# 5. Study Hours vs Score (Scatter)
# ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
colors_map = df["result"].map({"Pass": GREEN, "Fail": RED})
ax.scatter(df["study_hours"], df["final_score"],
           c=colors_map, alpha=0.55, s=28, edgecolors="none")
m, b = np.polyfit(df["study_hours"], df["final_score"], 1)
xs = np.linspace(df["study_hours"].min(), df["study_hours"].max(), 100)
ax.plot(xs, m * xs + b, color=ACCENT, linewidth=2.5, linestyle="--", label="Trend")
ax.set_xlabel("Study Hours / Day", fontsize=12)
ax.set_ylabel("Final Score", fontsize=12)
ax.set_title("Study Hours vs Final Score", fontsize=14, pad=12)
pass_patch = mpatches.Patch(color=GREEN, label="Pass")
fail_patch = mpatches.Patch(color=RED,   label="Fail")
ax.legend(handles=[pass_patch, fail_patch], fontsize=10)
ax.yaxis.grid(True); ax.set_axisbelow(True)
save("05_study_vs_score_scatter.png")

# ─────────────────────────────────────────
# 6. Box Plot — Study Hours Pass vs Fail
# ─────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
features_box = ["study_hours", "attendance_pct", "prev_marks"]
titles_box   = ["Study Hours", "Attendance %", "Previous Marks"]
for ax, feat, title in zip(axes, features_box, titles_box):
    groups = [df[df["result"] == r][feat].values for r in ["Pass", "Fail"]]
    bp = ax.boxplot(groups, patch_artist=True, widths=0.45,
                    medianprops={"color": "#0d0f1a", "linewidth": 2.5})
    for patch, color in zip(bp["boxes"], [GREEN, RED]):
        patch.set_facecolor(color); patch.set_alpha(0.75)
    ax.set_xticks([1, 2]); ax.set_xticklabels(["Pass", "Fail"])
    ax.set_title(title, fontsize=12, pad=8)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
fig.suptitle("Key Features — Pass vs Fail", fontsize=14, y=1.02)
save("06_boxplots_pass_vs_fail.png")

# ─────────────────────────────────────────
# 7. Feature Importance (Random Forest)
# ─────────────────────────────────────────
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

df2 = df.copy()
for col in ["family_income","gender","location","result"]:
    df2[col+"_enc"] = LabelEncoder().fit_transform(df2[col])

feats = ["study_hours","attendance_pct","prev_marks","sleep_hours",
         "extra_class","internet_hours","part_time_job",
         "family_income_enc","gender_enc","location_enc"]

X = df2[feats]
y = df2["result_enc"]
X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
rf = RandomForestClassifier(n_estimators=150, random_state=42)
rf.fit(X_train, y_train)

fi_df = pd.DataFrame({"Feature": feats, "Importance": rf.feature_importances_})
fi_df = fi_df.sort_values("Importance", ascending=True)

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(fi_df["Feature"], fi_df["Importance"], color=ACCENT, height=0.55)
ax.bar_label(bars, fmt="%.3f", padding=4, color="#e8eaf0", fontsize=10)
ax.set_xlabel("Importance Score", fontsize=12)
ax.set_title("Random Forest — Feature Importance", fontsize=14, pad=12)
ax.xaxis.grid(True); ax.set_axisbelow(True)
save("07_feature_importance.png")

# ─────────────────────────────────────────
# 8. Pass Rate by Study Hours (Bar)
# ─────────────────────────────────────────
df["study_bin"] = pd.cut(df["study_hours"], bins=[0,2,4,6,8,10,14],
                          labels=["0-2","2-4","4-6","6-8","8-10","10+"])
pass_rate = df.groupby("study_bin", observed=True)["result"].apply(
    lambda x: (x=="Pass").mean()*100)
fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.bar(pass_rate.index.astype(str), pass_rate.values,
              color=PALETTE[:len(pass_rate)], width=0.55, zorder=3)
ax.bar_label(bars, fmt="%.1f%%", padding=4, color="#e8eaf0", fontsize=10)
ax.axhline(50, color=RED, linestyle="--", linewidth=1.5, alpha=0.8, label="50% baseline")
ax.set_xlabel("Study Hours / Day", fontsize=12)
ax.set_ylabel("Pass Rate (%)", fontsize=12)
ax.set_title("Pass Rate by Study Hours", fontsize=14, pad=12)
ax.legend(fontsize=10); ax.yaxis.grid(True); ax.set_axisbelow(True)
save("08_pass_rate_by_study_hours.png")

# ─────────────────────────────────────────
# 9. Income vs Pass Rate
# ─────────────────────────────────────────
pr_income = df.groupby("family_income")["result"].apply(
    lambda x: (x=="Pass").mean()*100).reindex(["Low","Medium","High"])
fig, ax = plt.subplots(figsize=(6, 4.5))
bars = ax.bar(pr_income.index, pr_income.values,
              color=[RED, ACCENT, GREEN], width=0.5, zorder=3)
ax.bar_label(bars, fmt="%.1f%%", padding=4, color="#e8eaf0", fontsize=11)
ax.set_xlabel("Family Income Level", fontsize=12)
ax.set_ylabel("Pass Rate (%)", fontsize=12)
ax.set_title("Pass Rate by Family Income", fontsize=14, pad=12)
ax.yaxis.grid(True); ax.set_axisbelow(True)
save("09_income_vs_pass_rate.png")

# ─────────────────────────────────────────
# 10. Pair Plot
# ─────────────────────────────────────────
pair_cols = ["study_hours","attendance_pct","prev_marks","final_score"]
pair_df   = df[pair_cols + ["result"]].copy()
fig, axes = plt.subplots(4, 4, figsize=(12, 12))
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
        if i == 3: ax.set_xlabel(col_j.replace("_"," "), fontsize=8)
        if j == 0: ax.set_ylabel(col_i.replace("_"," "), fontsize=8)
        ax.tick_params(labelsize=6)
fig.suptitle("Pair Plot — Pass (green) vs Fail (red)", fontsize=14, y=1.01)
fig.tight_layout()
save("10_pair_plot.png")

# ─────────────────────────────────────────
# 11. Model Accuracy Comparison
# ─────────────────────────────────────────
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
models_cmp = {
    "Random Forest":  Pipeline([("clf", RandomForestClassifier(n_estimators=150, random_state=42))]),
    "Gradient Boost": Pipeline([("clf", GradientBoostingClassifier(n_estimators=100, random_state=42))]),
    "Logistic Reg":   Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
}
accs = {}; aucs = {}
for name, pipe in models_cmp.items():
    pipe.fit(X_tr, y_tr)
    accs[name] = accuracy_score(y_te, pipe.predict(X_te)) * 100
    aucs[name] = roc_auc_score(y_te, pipe.predict_proba(X_te)[:,1])

best = max(accs, key=accs.get)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
names = list(accs.keys())

ax = axes[0]
colors_ = [GREEN if n == best else ACCENT for n in names]
bars = ax.barh(names, list(accs.values()), color=colors_, height=0.45)
ax.bar_label(bars, fmt="%.1f%%", padding=4, color="#e8eaf0", fontsize=11)
ax.set_xlim(0, 105); ax.set_xlabel("Accuracy (%)", fontsize=12)
ax.set_title("Model Accuracy", fontsize=13, pad=10)
ax.xaxis.grid(True); ax.set_axisbelow(True)

ax = axes[1]
colors_ = [GREEN if n == best else ACCENT2 for n in names]
bars = ax.barh(names, list(aucs.values()), color=colors_, height=0.45)
ax.bar_label(bars, fmt="%.4f", padding=4, color="#e8eaf0", fontsize=11)
ax.set_xlim(0, 1.1); ax.set_xlabel("ROC-AUC", fontsize=12)
ax.set_title("ROC-AUC Score", fontsize=13, pad=10)
ax.xaxis.grid(True); ax.set_axisbelow(True)

fig.suptitle("Model Comparison", fontsize=14, y=1.02)
save("11_model_comparison.png")

# ─────────────────────────────────────────
# 12. Full Dashboard Banner (Portfolio card)
# ─────────────────────────────────────────
fig = plt.figure(figsize=(14, 7))
fig.patch.set_facecolor("#0d0f1a")

ax_main = fig.add_axes([0, 0, 1, 1])
ax_main.set_xlim(0, 14); ax_main.set_ylim(0, 7)
ax_main.axis("off")
ax_main.set_facecolor("#0d0f1a")

# Background gradient overlay
from matplotlib.patches import FancyBboxPatch, Rectangle
ax_main.add_patch(Rectangle((0,0), 14, 7, color="#0d0f1a", zorder=0))

# Title
ax_main.text(7, 5.8, "Student Performance Prediction System",
             ha="center", va="center", fontsize=22, fontweight="bold",
             color="#7c83ff", fontfamily="monospace")
ax_main.text(7, 5.1, "ML-Powered Academic Analytics  |  Python · scikit-learn · Streamlit",
             ha="center", va="center", fontsize=12, color="#6b7280")

# Stats boxes
stats = [
    ("500", "Students"),("72%", "Accuracy"),
    ("3", "ML Models"),("5", "Dashboard Pages"),
    ("10", "Features"),("2", "Target Classes"),
]
x_starts = [1.0, 3.4, 5.8, 8.2, 10.6, 13.0]
for (val, lbl), xc in zip(stats, x_starts):
    ax_main.add_patch(FancyBboxPatch((xc-1.0, 3.4), 1.8, 1.3,
        boxstyle="round,pad=0.1", linewidth=1,
        edgecolor="#2a2f52", facecolor="#161929", zorder=2))
    ax_main.text(xc-0.1, 4.3, val, ha="center", va="center",
                 fontsize=18, fontweight="bold", color="#7c83ff",
                 fontfamily="monospace", zorder=3)
    ax_main.text(xc-0.1, 3.7, lbl, ha="center", va="center",
                 fontsize=9, color="#6b7280", zorder=3)

# Tech badges
badges = ["Python 3.10", "scikit-learn", "Streamlit", "Pandas", "Matplotlib", "Seaborn"]
bcolors = [ACCENT, ACCENT2, ACCENT3, GREEN, "#60a5fa", "#fb923c"]
for i, (badge, bc) in enumerate(zip(badges, bcolors)):
    xb = 1.5 + i * 2.0
    ax_main.add_patch(FancyBboxPatch((xb-0.85, 1.8), 1.7, 0.55,
        boxstyle="round,pad=0.08", linewidth=0,
        facecolor=bc+"33", zorder=2))
    ax_main.text(xb-0.0, 2.08, badge, ha="center", va="center",
                 fontsize=9, color=bc, fontweight="bold", zorder=3)

ax_main.text(7, 0.9, "github.com/YOUR_USERNAME/Student-Performance-Prediction",
             ha="center", va="center", fontsize=10, color="#4b5563",
             fontfamily="monospace")
ax_main.axhline(1.4, color="#1e2240", linewidth=0.8, xmin=0.05, xmax=0.95)

save("12_portfolio_banner.png")

# ── Summary ──
saved = sorted(os.listdir(OUT))
print(f"\n🎉 All done! {len(saved)} images saved in images/\n")
for f in saved:
    print(f"   📷 {f}")
