"""
STEPS 4-6 - Modeling, evaluation, fairness audit and bias mitigation.

Experiments
  A  study-only features            (fairness through unawareness, Cohausz et al. 2024)
  B  study + demographic features   (age_band, imd_band, highest_education)
Models: Logistic Regression, Random Forest, XGBoost (Bettahi et al. 2025)
Fairness: DP ratio, Equalized Odds, recall gap, ABROCA per sensitive attribute (Idowu 2024)
Mitigation on the best experiment-A model: (1) reweighing, (2) group thresholds (equal opportunity)

Run:  python src/train_evaluate.py
Outputs go to results/ and models/.
"""
import json
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config as C
from fairness_metrics import fairness_summary, prepare_groups

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:                               # fallback so the script still runs
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_XGB = False
    print("WARNING: xgboost not installed - using HistGradientBoosting instead.")

start = time.time()

# ------------------------------------------------------------------ 1. Load data
df = pd.read_csv(C.BASE_DATASET, na_values=["?"])
numerical_study = list(C.STUDY_NUMERICAL)
if C.SPARK_FEATURES.exists():
    spark = pd.read_csv(C.SPARK_FEATURES)
    keys = ["code_module", "code_presentation", "id_student"]
    spark = spark[keys + [c for c in C.SPARK_NUMERICAL if c in spark.columns]]
    df = df.merge(spark, on=keys, how="left")
    count_cols = [c for c in spark.columns if c not in keys + ["avg_score_28"]]
    df[count_cols] = df[count_cols].fillna(0)
    numerical_study += [c for c in C.SPARK_NUMERICAL if c in df.columns]
    print(f"Using {len(numerical_study) - len(C.STUDY_NUMERICAL)} PySpark behaviour features.")
else:
    print("spark_day28_features.csv not found - using base features only.")

y = df[C.TARGET].values
groups_id = df[C.GROUP_COL].values

EXPERIMENTS = {
    "A_study_only": (C.STUDY_CATEGORICAL, numerical_study),
    "B_study_plus_demographics": (C.STUDY_CATEGORICAL + C.DEMOGRAPHIC_CATEGORICAL, numerical_study),
}

# ------------------------------------------------------------------ 2. Split (same as prepare_data.py)
outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=C.RANDOM_STATE)
train_idx, test_idx = next(outer.split(df, y, groups=groups_id))
inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=C.RANDOM_STATE)
fit_rel, val_rel = next(inner.split(train_idx, y[train_idx], groups=groups_id[train_idx]))
fit_idx, val_idx = train_idx[fit_rel], train_idx[val_rel]
print(f"Fit: {len(fit_idx):,}  Validation: {len(val_idx):,}  Test: {len(test_idx):,}")

pos_weight = (y[fit_idx] == 0).sum() / (y[fit_idx] == 1).sum()


def make_preprocessor(cat, num):
    return ColumnTransformer([
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
    ])


def make_models():
    models = {
        "LogisticRegression": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                               class_weight="balanced", n_jobs=-1,
                                               random_state=C.RANDOM_STATE),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6,
                                          subsample=0.8, colsample_bytree=0.8,
                                          scale_pos_weight=pos_weight, eval_metric="logloss",
                                          n_jobs=-1, random_state=C.RANDOM_STATE)
    else:
        models["XGBoost"] = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                           class_weight="balanced",
                                                           random_state=C.RANDOM_STATE)
    return models


def best_threshold(y_true, prob):
    """Threshold that maximises F1 on the validation set (Bettahi et al. 2025)."""
    grid = np.arange(0.05, 0.96, 0.01)
    scores = [f1_score(y_true, (prob >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def perf(y_true, prob, thr):
    pred = (prob >= thr).astype(int)
    return {"threshold": thr,
            "accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred),
            "f1": f1_score(y_true, pred),
            "auc_roc": roc_auc_score(y_true, prob),
            "pr_auc": average_precision_score(y_true, prob)}


test_df = df.iloc[test_idx].reset_index(drop=True)
y_test = y[test_idx]
sens_groups = {a: prepare_groups(test_df[a], C.MIN_GROUP_SIZE) for a in C.SENSITIVE_ATTRIBUTES}


def audit(name, prob, thr):
    pred = (prob >= thr).astype(int)
    rows, details = [], []
    for attr, g in sens_groups.items():
        summary, table = fairness_summary(y_test, pred, prob, g)
        rows.append({"setting": name, "attribute": attr, **summary})
        table.insert(0, "attribute", attr); table.insert(0, "setting", name)
        details.append(table)
    return rows, details


# ------------------------------------------------------------------ 3. Train & evaluate
perf_rows, fair_rows, fair_details = [], [], []
fitted, test_probs = {}, {}
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=C.RANDOM_STATE)

for exp, (cat, num) in EXPERIMENTS.items():
    X = df[cat + num]
    for model_name, model in make_models().items():
        pipe = Pipeline([("prep", make_preprocessor(cat, num)), ("model", model)])

        cv_auc = cross_val_score(pipe, X.iloc[train_idx], y[train_idx], groups=groups_id[train_idx],
                                 cv=cv, scoring="roc_auc", n_jobs=1)

        pipe.fit(X.iloc[fit_idx], y[fit_idx])
        thr = best_threshold(y[val_idx], pipe.predict_proba(X.iloc[val_idx])[:, 1])
        prob = pipe.predict_proba(X.iloc[test_idx])[:, 1]

        key = f"{exp} | {model_name}"
        fitted[key] = (pipe, thr, cat, num)
        test_probs[key] = prob
        perf_rows.append({"experiment": exp, "model": model_name,
                          **perf(y_test, prob, thr),
                          "cv_auc_mean": cv_auc.mean(), "cv_auc_std": cv_auc.std()})
        r, d = audit(key, prob, thr)
        fair_rows += r; fair_details += d
        print(f"{key:55s} F1={perf_rows[-1]['f1']:.3f}  AUC={perf_rows[-1]['auc_roc']:.3f}  "
              f"recall={perf_rows[-1]['recall']:.3f}")

perf_df = pd.DataFrame(perf_rows)

# ------------------------------------------------------------------ 4. Demographic effect (Cohausz Table 5)
effect_rows = []
for model_name in make_models():
    a, b = f"A_study_only | {model_name}", f"B_study_plus_demographics | {model_name}"
    pa = (test_probs[a] >= fitted[a][1]).astype(int)
    pb = (test_probs[b] >= fitted[b][1]).astype(int)
    effect_rows.append({"model": model_name,
                        "pct_predictions_changed": (pa != pb).mean() * 100,
                        "mean_abs_prob_change": np.abs(test_probs[a] - test_probs[b]).mean()})
effect_df = pd.DataFrame(effect_rows)

# ------------------------------------------------------------------ 5. Bias mitigation (best experiment-A model)
a_rows = perf_df[perf_df.experiment == "A_study_only"]
best_model_name = a_rows.sort_values("cv_auc_mean", ascending=False).iloc[0]["model"]
base_key = f"A_study_only | {best_model_name}"
base_pipe, base_thr, cat, num = fitted[base_key]
X = df[cat + num]
attr = C.MITIGATION_ATTRIBUTE
print(f"\nMitigating bias on '{base_key}' for attribute '{attr}'")

# (1) Reweighing (Kamiran & Calders): weight = P(A)P(Y) / P(A,Y)
fit_attr = df[attr].iloc[fit_idx].astype(str).values
fit_y = y[fit_idx]
w = np.ones(len(fit_idx))
for a_val in np.unique(fit_attr):
    for y_val in (0, 1):
        m = (fit_attr == a_val) & (fit_y == y_val)
        if m.sum():
            w[m] = (fit_attr == a_val).mean() * (fit_y == y_val).mean() / m.mean()
rw_pipe = Pipeline([("prep", make_preprocessor(cat, num)), ("model", make_models()[best_model_name])])
rw_pipe.fit(X.iloc[fit_idx], fit_y, model__sample_weight=w)
rw_thr = best_threshold(y[val_idx], rw_pipe.predict_proba(X.iloc[val_idx])[:, 1])
rw_prob = rw_pipe.predict_proba(X.iloc[test_idx])[:, 1]

# (2) Group-specific thresholds for equal opportunity (Lee & Kizilcec 2020, reviewed in Idowu 2024)
val_prob = base_pipe.predict_proba(X.iloc[val_idx])[:, 1]
val_attr = df[attr].iloc[val_idx].astype(str).values
target_recall = recall_score(y[val_idx], (val_prob >= base_thr).astype(int))
group_thr = {}
for a_val in np.unique(val_attr):
    m = val_attr == a_val
    pos = np.sort(val_prob[m & (y[val_idx] == 1)])
    # highest threshold whose recall for this group reaches the overall recall
    group_thr[a_val] = float(np.quantile(pos, 1 - target_recall)) if len(pos) else base_thr
test_attr = df[attr].iloc[test_idx].astype(str).values
base_prob = test_probs[base_key]
gt_pred = np.array([p >= group_thr.get(a, base_thr) for p, a in zip(base_prob, test_attr)]).astype(int)

mit_rows = []
for name, prob, pred, thr in [
    ("Baseline (no mitigation)", base_prob, (base_prob >= base_thr).astype(int), base_thr),
    ("Reweighing", rw_prob, (rw_prob >= rw_thr).astype(int), rw_thr),
    ("Group thresholds", base_prob, gt_pred, np.nan),
]:
    summary, table = fairness_summary(y_test, pred, prob, sens_groups[attr])
    mit_rows.append({"method": name, "attribute": attr,
                     "accuracy": accuracy_score(y_test, pred),
                     "precision": precision_score(y_test, pred), "recall": recall_score(y_test, pred),
                     "f1": f1_score(y_test, pred), "auc_roc": roc_auc_score(y_test, prob), **summary})
    table.insert(0, "attribute", attr); table.insert(0, "setting", f"Mitigation | {name}")
    fair_details.append(table)
mit_df = pd.DataFrame(mit_rows)

# ------------------------------------------------------------------ 6. Save results
perf_df.to_csv(C.RESULTS_DIR / "model_comparison.csv", index=False)
pd.DataFrame(fair_rows).to_csv(C.RESULTS_DIR / "fairness_summary.csv", index=False)
pd.concat(fair_details).to_csv(C.RESULTS_DIR / "fairness_by_group.csv", index=False)
effect_df.to_csv(C.RESULTS_DIR / "demographic_effect.csv", index=False)
mit_df.to_csv(C.RESULTS_DIR / "mitigation.csv", index=False)

pred_out = test_df[["id_student", "code_module", "code_presentation"] + C.SENSITIVE_ATTRIBUTES].copy()
pred_out["dropout"] = y_test
for k, p in test_probs.items():
    pred_out["prob | " + k] = p
pred_out.to_csv(C.RESULTS_DIR / "test_predictions.csv", index=False)

joblib.dump({"pipeline": base_pipe, "threshold": base_thr, "categorical": cat, "numerical": num,
             "name": base_key, "group_thresholds": group_thr, "mitigation_attribute": attr},
            C.MODELS_DIR / "final_model.pkl")
joblib.dump({"pipeline": rw_pipe, "threshold": rw_thr, "categorical": cat, "numerical": num,
             "name": base_key + " + reweighing"}, C.MODELS_DIR / "final_model_reweighed.pkl")

summary = {"n_records": int(len(df)), "dropout_rate": float(y.mean()),
           "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
           "features_A": cat + num, "demographic_features_B": C.DEMOGRAPHIC_CATEGORICAL,
           "best_model": base_key, "xgboost_available": HAS_XGB,
           "runtime_seconds": round(time.time() - start, 1)}
(C.RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

# ROC curves
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, exp in zip(axes, EXPERIMENTS):
    for k, p in test_probs.items():
        if k.startswith(exp):
            fpr, tpr, _ = roc_curve(y_test, p)
            ax.plot(fpr, tpr, label=f"{k.split(' | ')[1]} (AUC={roc_auc_score(y_test, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_title(exp); ax.set_xlabel("False positive rate"); ax.legend(loc="lower right")
axes[0].set_ylabel("True positive rate")
plt.tight_layout(); plt.savefig(C.FIGURES_DIR / "roc_curves.png", dpi=150); plt.close()

pd.set_option("display.width", 200)
print("\n=== Model comparison ===\n", perf_df.round(3).to_string(index=False))
print("\n=== Demographic effect (A vs B) ===\n", effect_df.round(3).to_string(index=False))
print("\n=== Mitigation ===\n", mit_df.round(3).to_string(index=False))
print(f"\nDone in {time.time() - start:.1f} s. Results in {C.RESULTS_DIR}")
