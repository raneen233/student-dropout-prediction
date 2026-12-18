"""
STEP 2 - Exploratory data analysis charts and descriptive statistics.

Run:  python ednet/ednet_eda.py   (after ednet_features.py)
Outputs: ednet_output/figures/eda_*.png, ednet_output/results/eda_descriptive_stats.csv
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C

R, FIG = C.RESULTS_DIR, C.FIGURES_DIR
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
BLUE, RED = "#2b6cb0", "#c53030"


def save(name):
    plt.tight_layout(); plt.savefig(FIG / name); plt.close()
    print("saved", name)


# 1. Actions by type
d = pd.read_csv(R / "eda_actions_by_type.csv")
plt.figure(figsize=(8, 4.5)); plt.barh(d.action_type[::-1], d["count"][::-1] / 1e6, color=BLUE)
plt.xlabel("Actions (millions)"); plt.title("What students do on the platform")
save("eda_actions_by_type.png")

# 2. Activity over time
d = pd.read_csv(R / "eda_activity_by_month.csv")
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(d.year_month, d.actions / 1e6, color=BLUE, marker="o", ms=3)
ax.set_ylabel("Actions (millions)", color=BLUE)
ax2 = ax.twinx(); ax2.plot(d.year_month, d.active_students / 1e3, color=RED, marker="o", ms=3)
ax2.set_ylabel("Active students (thousands)", color=RED)
ax.set_xticks(range(0, len(d), max(1, len(d) // 12))); ax.tick_params(axis="x", rotation=45)
ax.set_title("Platform activity by month")
save("eda_activity_by_month.png")

# 3. Activity by hour of day
d = pd.read_csv(R / "eda_actions_by_hour.csv")
plt.figure(figsize=(8, 4)); plt.bar(d.hour, d["count"] / 1e6, color=BLUE)
plt.xlabel("Hour of day (UTC)"); plt.ylabel("Actions (millions)"); plt.title("When students study")
save("eda_actions_by_hour.png")

# 4. Distribution of total actions per student (long tail)
s = pd.read_csv(R / "eda_student_summary.csv")
plt.figure(figsize=(8, 4)); plt.hist(np.log10(s.total_actions.clip(lower=1)), bins=50, color=BLUE)
plt.xlabel("Total actions per student (log10)"); plt.ylabel("Students")
plt.title("Most students do little; a few do a lot")
save("eda_actions_per_student.png")

# 5-7. Model dataset: dropout rate and feature differences
f = pd.read_csv(C.FEATURES_CSV)
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
f.dropout.value_counts().sort_index().plot.bar(ax=axes[0], color=[BLUE, RED])
axes[0].set_xticklabels(["stayed (0)", "dropped out (1)"], rotation=0); axes[0].set_title("Class balance")
for ax, col in zip(axes[1:], ["platform_group", "payer_group"]):
    f.groupby(col).dropout.mean().plot.bar(ax=ax, color=BLUE)
    ax.set_title(f"Dropout rate by {col}"); ax.set_ylim(0, 1); ax.tick_params(axis="x", rotation=0)
save("eda_dropout_rates.png")

cols = ["n_actions", "active_days", "n_questions_answered", "accuracy", "n_lectures", "actions_day4_7"]
fig, axes = plt.subplots(2, 3, figsize=(12, 6))
for ax, col in zip(axes.flat, cols):
    data = [f.loc[f.dropout == k, col].dropna() for k in (0, 1)]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks([1, 2]); ax.set_xticklabels(["stayed", "dropped"]); ax.set_title(col)
fig.suptitle("First-7-days behaviour: students who stay vs drop out")
save("eda_features_by_outcome.png")

num = f.select_dtypes("number").drop(columns=["user_id"], errors="ignore")
corr = num.corr()
plt.figure(figsize=(11, 9)); plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
plt.xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7); plt.yticks(range(len(corr)), corr.columns, fontsize=7)
plt.colorbar(shrink=0.7); plt.title("Feature correlations")
save("eda_correlation.png")

stats = num.describe().T
stats["missing_%"] = num.isna().mean() * 100
stats.to_csv(R / "eda_descriptive_stats.csv")
print(stats.round(2).to_string())
