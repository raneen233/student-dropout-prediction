"""
STEP 4 (explainability) - SHAP explanations for the final model (Bettahi et al. 2025).

Outputs (results/):
  shap_importance.csv        mean |SHAP| per feature (global importance)
  shap_risk_protective.csv   average signed SHAP: + pushes towards dropout, - protects
  shap_students.csv          per-student SHAP values + probability + review flags (for the dashboard)
  figures/shap_summary.png, figures/shap_bar.png

Run:  python src/explain_shap.py   (after train_evaluate.py)
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import GroupShuffleSplit

import config as C

N_EXPLAIN = 2000       # students explained (keeps runtime low)
N_BACKGROUND = 300

bundle = joblib.load(C.MODELS_DIR / "final_model.pkl")
pipe, thr = bundle["pipeline"], bundle["threshold"]
cat, num = bundle["categorical"], bundle["numerical"]
prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
print("Explaining:", bundle["name"])

# Rebuild the same test split as train_evaluate.py
df = pd.read_csv(C.BASE_DATASET, na_values=["?"])
if C.SPARK_FEATURES.exists():
    keys = ["code_module", "code_presentation", "id_student"]
    spark = pd.read_csv(C.SPARK_FEATURES)
    df = df.merge(spark, on=keys, how="left")
    count_cols = [c for c in spark.columns if c not in keys + ["avg_score_28"]]
    df[count_cols] = df[count_cols].fillna(0)
split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=C.RANDOM_STATE)
train_idx, test_idx = next(split.split(df, df[C.TARGET], groups=df[C.GROUP_COL]))

X_train = prep.transform(df.iloc[train_idx][cat + num])
test_rows = df.iloc[test_idx].sample(n=min(N_EXPLAIN, len(test_idx)), random_state=C.RANDOM_STATE)
X_test = prep.transform(test_rows[cat + num])
names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]

rng = np.random.default_rng(C.RANDOM_STATE)
background = X_train[rng.choice(len(X_train), N_BACKGROUND, replace=False)]

explainer = shap.Explainer(model, background, feature_names=names)
sv = explainer(X_test)
values = sv.values
if values.ndim == 3:                 # e.g. RandomForest returns one set per class
    values = values[:, :, 1]
    sv = shap.Explanation(values, sv.base_values[:, 1], data=X_test, feature_names=names)

# Global importance + risk vs protective factors
imp = pd.DataFrame({"feature": names,
                    "mean_abs_shap": np.abs(values).mean(axis=0),
                    "mean_shap": values.mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
imp.to_csv(C.RESULTS_DIR / "shap_importance.csv", index=False)

# For each feature: average SHAP when it pushes risk up vs down
pos = np.where(values > 0, values, 0).mean(axis=0)
neg = np.where(values < 0, values, 0).mean(axis=0)
rp = pd.DataFrame({"feature": names, "risk_contribution": pos, "protective_contribution": neg})
rp.to_csv(C.RESULTS_DIR / "shap_risk_protective.csv", index=False)

# Per-student explanations + review flags
prob = pipe.predict_proba(test_rows[cat + num])[:, 1]
y_true = test_rows[C.TARGET].values
pred = (prob >= thr).astype(int)
students = pd.DataFrame(values, columns=[f"shap::{n}" for n in names])
students.insert(0, "id_student", test_rows["id_student"].values)
students.insert(1, "code_module", test_rows["code_module"].values)
students.insert(2, "code_presentation", test_rows["code_presentation"].values)
students.insert(3, "dropout_true", y_true)
students.insert(4, "dropout_prob", prob)
students.insert(5, "predicted", pred)
students["flag_ambiguous"] = np.abs(prob - thr) < 0.05
students["flag_confident_wrong"] = (pred != y_true) & (np.maximum(prob, 1 - prob) > 0.8)
total = np.abs(values).sum(axis=1)
students["flag_anomalous"] = total > np.quantile(total, 0.95)
for col in C.SENSITIVE_ATTRIBUTES + num:
    students[f"value::{col}"] = test_rows[col].values
students.to_csv(C.RESULTS_DIR / "shap_students.csv", index=False)

# Figures
shap.plots.beeswarm(sv, max_display=15, show=False)
plt.tight_layout(); plt.savefig(C.FIGURES_DIR / "shap_summary.png", dpi=150, bbox_inches="tight"); plt.close()
shap.plots.bar(sv, max_display=15, show=False)
plt.tight_layout(); plt.savefig(C.FIGURES_DIR / "shap_bar.png", dpi=150, bbox_inches="tight"); plt.close()

print(imp.head(15).round(4).to_string(index=False))
print(f"Flags -> ambiguous: {students.flag_ambiguous.sum()}, confident wrong: "
      f"{students.flag_confident_wrong.sum()}, anomalous: {students.flag_anomalous.sum()}")
print("Saved SHAP results to", C.RESULTS_DIR)
