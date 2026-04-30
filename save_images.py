"""
save_images.py
--------------
Auto-generates and saves all project charts to images/ folder.
Run: python save_images.py
"""

import sys
import os
sys.path.insert(0, "src")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
import warnings
warnings.filterwarnings("ignore")

# ── Setup ──────────────────────────────────────────────
os.makedirs("images", exist_ok=True)

ACCENT  = "#7c83ff"
ACCENT2 = "#c084fc"
ACCENT3 = "#f472b6"
GREEN   = "#4ade80"
RED     = "#f87171"
PALETTE = [ACCENT, ACCENT2, ACCENT3, GREEN, RED, "#60a5fa", "#fb923c"]
BG      = "#12152a"
BG2     = "#0d0f1a"
GRID    = "#1e2240"

plt.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    BG,
    "axes.edgecolor":    "#2a2f52",
    "axes.labelcolor":   "#a0aec0",
    "axes.titlecolor":   "#e8eaf0",
    "xtick.color":       "#6b7280",
    "ytick.color":       "#6b7280",
    "text.color":        "#e8eaf0",
    "grid.color":        GRID,
    "grid.linewidth":    0.6,
    "legend.facecolor":  "#161929",
    "legend.edgecolor":  "#2a2f52",
    "figure.autolayout": True,
    "savefig.dpi":       180,
    "savefig.bbox":      "tight",
    "savefig.facecolor": BG2,
})

# ── Data ───────────────────────────────────────────────
from generate_data import generate_dataset
df = generate_dataset(500, 42)

le_income   = LabelEncoder().fit(df["family_income"])
le_gender   = LabelEncoder().fit(df["gender"])
le_location = LabelEncoder().fit(df["location"])
le_result   = LabelEncoder().fit(df["result"])

df2 = df.copy()
df2["family_income_enc"] = le_income.transform(df2["family_income"])
df2["gender_enc"]        = le_gender.transform(df2["gender"])
df2["location_enc"]      = le_location.transform(df2["location"])

FEATURES = [
    "study_hours", "attendance_pct", "prev_marks", "sleep_hours",
    "extra_class", "internet_hours", "part_time_job",
    "family_income_enc", "gender_enc", "location_enc"
]
X = df2[FEATURES]
y = le_result.transform(df2["result"])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

rf  = Pipeline([("clf", RandomForestClassifier(n_estimators=150, random_state=42))])
gbm = Pipeline([("clf", GradientBoostingClassifier(n_estimators=100, random_state=42))])
lr  = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))])

for m in [rf, gbm, lr]:
    m.fit(X_train, y_train)

saved = []

def save(name):
    path = f"images/{name}.png"
    plt.savefig(path)
    plt.close()
    saved.append(path)
    print(f"  ✅ saved → {path}")


# ════════════════════════════════════════════════════════
print("\n[1] Grade Distribution")
grade_counts = df["grade"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(grade_counts.index, grade_counts.values,
              color=PALETTE[:len(grade_counts)], width=0.55, zorder=3)
ax.bar_label(bars, fmt="%d", padding=4, color="#e8eaf0", fontsize=11)
ax.set_xlabel("Grade"); ax.set_ylabel("Count")
ax.set_title("Grade Distribution", fontsize=13, pad=12)
ax.yaxis.grid(True); ax.set_axisbelow(True)
save("01_grade_distribution")


# ════════════════════════════════════════════════════════
print("[2] Score Distribution")
avg_score = df["final_score"].mean()
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(df["final_score"], bins=30, color=ACCENT, alpha=0.85, edgecolor=BG2, zorder=3)
ax.axvline(avg_score, color=ACCENT3, linestyle="--", linewidth=2, label=f"Mean {avg_score:.1f}")
ax.axvline(50, color=RED, linestyle=":", linewidth=2, label="Pass Line (50)")
ax.set_xlabel("Final Score"); ax.set_ylabel("Frequency")
ax.set_title("Final Score Histogram", fontsize=13, pad=12)
ax.legend(fontsize=10); ax.yaxis.grid(True); ax.set_axisbelow(True)
save("02_score_distribution")


# ════════════════════════════════════════════════════════
print("[3] Pass vs Fail Pie")
pf = df["result"].value_counts()
fig, ax = plt.subplots(figsize=(5, 5))
wedges, texts, autotexts = ax.pie(
    pf.values, labels=pf.index,
    colors=[GREEN, RED], autopct="%1.1f%%", startangle=90,
    wedgeprops={"edgecolor": BG2, "linewidth": 3},
    textprops={"color": "#e8eaf0", "fontsize": 13}
)
for at in autotexts: at.set_color(BG2); at.set_fontweight("bold")
ax.set_title("Pass vs Fail Split", fontsize=13, pad=12)
save("03_pass_fail_pie")


# ════════════════════════════════════════════════════════
print("[4] Correlation Heatmap")
num_cols = ["study_hours","attendance_pct","prev_marks","sleep_hours","internet_hours","final_score"]
corr = df[num_cols].corr()
fig, ax = plt.subplots(figsize=(7, 6))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f",
    cmap=sns.diverging_palette(240, 10, as_cmap=True),
    linewidths=0.8, linecolor=BG2, ax=ax, annot_kws={"size": 10}
)
ax.set_title("Feature Correlation Heatmap", fontsize=13, pad=12)
save("04_correlation_heatmap")


# ════════════════════════════════════════════════════════
print("[5] Study Hours vs Final Score Scatter")
colors_map = df["result"].map({"Pass": GREEN, "Fail": RED})
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(df["study_hours"], df["final_score"], c=colors_map, alpha=0.55, s=25, edgecolors="none")
m, b = np.polyfit(df["study_hours"], df["final_score"], 1)
xs = np.linspace(df["study_hours"].min(), df["study_hours"].max(), 100)
ax.plot(xs, m*xs+b, color=ACCENT, linewidth=2.5, linestyle="--", label="Trend")
ax.set_xlabel("Study Hours / Day"); ax.set_ylabel("Final Score")
ax.set_title("Study Hours vs Final Score", fontsize=13, pad=12)
pass_patch = mpatches.Patch(color=GREEN, label="Pass")
fail_patch = mpatches.Patch(color=RED,   label="Fail")
ax.legend(handles=[pass_patch, fail_patch, mpatches.Patch(color=ACCENT, label="Trend")], fontsize=10)
ax.yaxis.grid(True); ax.set_axisbelow(True)
save("05_scatter_study_score")


# ════════════════════════════════════════════════════════
print("[6] Box Plots — Key Features by Result")
feat_list = ["study_hours", "attendance_pct", "prev_marks", "internet_hours"]
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, feat in zip(axes, feat_list):
    groups = [df[df["result"] == r][feat].values for r in ["Pass", "Fail"]]
    bp = ax.boxplot(groups, patch_artist=True, widths=0.45,
                    medianprops={"color": BG2, "linewidth": 2.5})
    for patch, color in zip(bp["boxes"], [GREEN, RED]):
        patch.set_facecolor(color); patch.set_alpha(0.75)
    ax.set_xticks([1, 2]); ax.set_xticklabels(["Pass", "Fail"])
    ax.set_title(feat.replace("_", " ").title(), fontsize=10, pad=8)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
fig.suptitle("Feature Distribution: Pass vs Fail", fontsize=13, y=1.02)
save("06_boxplots_features")


# ════════════════════════════════════════════════════════
print("[7] Model Accuracy Comparison")
model_names = ["Random Forest", "Gradient Boost", "Logistic Reg"]
pipelines   = [rf, gbm, lr]
accs  = [accuracy_score(y_test, p.predict(X_test)) * 100 for p in pipelines]
aucs  = [roc_auc_score(y_test, p.predict_proba(X_test)[:,1]) for p in pipelines]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

best_idx = accs.index(max(accs))
colors_  = [GREEN if i == best_idx else ACCENT for i in range(3)]

bars = axes[0].barh(model_names, accs, color=colors_, height=0.45)
axes[0].bar_label(bars, fmt="%.1f%%", padding=4, color="#e8eaf0", fontsize=10)
axes[0].set_xlim(0, 105); axes[0].set_xlabel("Accuracy (%)")
axes[0].set_title("Model Accuracy", fontsize=12, pad=10)
axes[0].xaxis.grid(True); axes[0].set_axisbelow(True)

bars2 = axes[1].barh(model_names, aucs, color=[ACCENT2]*3, height=0.45)
axes[1].bar_label(bars2, fmt="%.4f", padding=4, color="#e8eaf0", fontsize=10)
axes[1].set_xlim(0, 1.1); axes[1].set_xlabel("ROC-AUC")
axes[1].set_title("ROC-AUC Score", fontsize=12, pad=10)
axes[1].xaxis.grid(True); axes[1].set_axisbelow(True)

fig.suptitle("Model Performance Comparison", fontsize=13, y=1.02)
save("07_model_comparison")


# ════════════════════════════════════════════════════════
print("[8] Confusion Matrices")
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, (name, pipe) in zip(axes, zip(model_names, pipelines)):
    cm = confusion_matrix(y_test, pipe.predict(X_test))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0,1]); ax.set_xticklabels(["Fail","Pass"])
    ax.set_yticks([0,1]); ax.set_yticklabels(["Fail","Pass"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(name, fontsize=11, pad=8)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()/2 else "#e8eaf0",
                    fontsize=16, fontweight="bold")
fig.suptitle("Confusion Matrices — All Models", fontsize=13, y=1.02)
save("08_confusion_matrices")


# ════════════════════════════════════════════════════════
print("[9] Feature Importance")
rf_clf      = rf.named_steps["clf"]
importances = rf_clf.feature_importances_
fi_df = pd.DataFrame({"Feature": FEATURES, "Importance": importances}).sort_values("Importance", ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(fi_df["Feature"], fi_df["Importance"], color=ACCENT, height=0.55)
ax.bar_label(bars, fmt="%.3f", padding=4, color="#e8eaf0", fontsize=9)
ax.set_xlabel("Importance")
ax.set_title("Feature Importance — Random Forest", fontsize=13, pad=12)
ax.xaxis.grid(True); ax.set_axisbelow(True)
save("09_feature_importance")


# ════════════════════════════════════════════════════════
print("[10] Attendance Bucket vs Avg Score")
bins = pd.cut(df["attendance_pct"], bins=[0,50,60,70,80,90,100])
grp  = df.groupby(bins, observed=True)["final_score"].mean()
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(range(len(grp)), grp.values, marker="o", color=ACCENT, linewidth=2.5, markersize=9)
ax.fill_between(range(len(grp)), grp.values, alpha=0.15, color=ACCENT)
ax.set_xticks(range(len(grp))); ax.set_xticklabels([str(i) for i in grp.index], rotation=15, fontsize=9)
ax.set_ylabel("Avg Final Score")
ax.set_title("Attendance vs Average Score", fontsize=13, pad=12)
ax.yaxis.grid(True); ax.set_axisbelow(True)
save("10_attendance_vs_score")


# ════════════════════════════════════════════════════════
print("[11] Study Hours Pass Rate Bar")
df["study_bin"] = pd.cut(df["study_hours"], bins=[0,2,4,6,8,10,14], labels=["0-2","2-4","4-6","6-8","8-10","10+"])
pass_rate = df.groupby("study_bin", observed=True)["result"].apply(lambda x: (x=="Pass").mean()*100)
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(pass_rate.index.astype(str), pass_rate.values, color=PALETTE[:len(pass_rate)], width=0.55, zorder=3)
ax.axhline(50, color=RED, linestyle="--", linewidth=1.8, alpha=0.8, label="50% threshold")
ax.set_xlabel("Study Hours / Day"); ax.set_ylabel("Pass Rate (%)")
ax.set_title("Pass Rate by Study Hours", fontsize=13, pad=12)
ax.legend(fontsize=10); ax.yaxis.grid(True); ax.set_axisbelow(True)
save("11_study_hours_passrate")


# ════════════════════════════════════════════════════════
print("[12] Income vs Pass Rate")
pr_income = df.groupby("family_income")["result"].apply(
    lambda x: (x=="Pass").mean()*100).reindex(["Low","Medium","High"])
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(pr_income.index, pr_income.values, color=[RED, ACCENT, GREEN], width=0.5, zorder=3)
ax.bar_label(bars, fmt="%.1f%%", padding=4, color="#e8eaf0", fontsize=11)
ax.set_ylabel("Pass Rate (%)"); ax.set_title("Family Income vs Pass Rate", fontsize=13, pad=12)
ax.yaxis.grid(True); ax.set_axisbelow(True)
save("12_income_passrate")


# ════════════════════════════════════════════════════════
print("[13] Urban vs Rural Violin")
loc_data = [df[df["location"] == l]["final_score"].values for l in ["Urban", "Rural"]]
fig, ax = plt.subplots(figsize=(6, 4))
vp = ax.violinplot(loc_data, showmedians=True, widths=0.6)
for i, body in enumerate(vp["bodies"]):
    body.set_facecolor([ACCENT, ACCENT2][i]); body.set_alpha(0.7)
vp["cmedians"].set_color(GREEN); vp["cmedians"].set_linewidth(2.5)
ax.set_xticks([1,2]); ax.set_xticklabels(["Urban","Rural"])
ax.set_ylabel("Final Score"); ax.set_title("Score by Location", fontsize=13, pad=12)
ax.yaxis.grid(True); ax.set_axisbelow(True)
save("13_urban_rural_violin")


# ════════════════════════════════════════════════════════
print("[14] Pair Plot")
pair_cols = ["study_hours","attendance_pct","prev_marks","final_score"]
pair_df   = df[pair_cols + ["result"]].copy()
fig, axes = plt.subplots(4, 4, figsize=(12, 12))
for i, col_i in enumerate(pair_cols):
    for j, col_j in enumerate(pair_cols):
        ax = axes[i][j]
        if i == j:
            for res, color in [("Pass", GREEN), ("Fail", RED)]:
                sub = pair_df[pair_df["result"] == res][col_i]
                ax.hist(sub, bins=18, color=color, alpha=0.6, density=True)
        else:
            for res, color in [("Pass", GREEN), ("Fail", RED)]:
                sub = pair_df[pair_df["result"] == res]
                ax.scatter(sub[col_j], sub[col_i], c=color, s=7, alpha=0.4)
        if i == 3: ax.set_xlabel(col_j.replace("_"," "), fontsize=8)
        if j == 0: ax.set_ylabel(col_i.replace("_"," "), fontsize=8)
        ax.tick_params(labelsize=7)
fig.suptitle("Pair Plot — Pass (green) vs Fail (red)", fontsize=13, y=1.01)
fig.tight_layout()
save("14_pair_plot")


# ════════════════════════════════════════════════════════
print("[15] Grade by Income Stacked Bar")
grade_income = df.groupby(["family_income","grade"]).size().unstack(fill_value=0)
grade_income = grade_income.reindex(["Low","Medium","High"])
fig, ax = plt.subplots(figsize=(8, 5))
bottoms = np.zeros(3)
for g, color in zip(["A","B","C","D","F"], PALETTE):
    if g in grade_income.columns:
        vals = grade_income[g].values
        ax.bar(grade_income.index, vals, bottom=bottoms, color=color, label=g, zorder=3)
        bottoms += vals
ax.set_xlabel("Family Income"); ax.set_ylabel("Count")
ax.set_title("Grade Breakdown by Family Income", fontsize=13, pad=12)
ax.legend(title="Grade", fontsize=10); ax.yaxis.grid(True); ax.set_axisbelow(True)
save("15_grade_by_income")


# ════════════════════════════════════════════════════════
print("\n" + "="*45)
print(f"✅ ALL DONE — {len(saved)} images saved to images/")
print("="*45)
for p in saved:
    print(f"  {p}")
