"""
STEPS 4-6 - Baseline vs proposed models, evaluation, fairness audit and bias mitigation (EdNet KT4).

Experiments
  A_behaviour             : first-7-days learning behaviour only (no platform, no payment info)
  B_behaviour_plus_access : A + platform share + payment/coupon/refund counts
Models: Logistic Regression (BASELINE), Random Forest, XGBoost
Proposed approach: best experiment-A model + bias mitigation (reweighing / group thresholds) + SHAP
Fairness groups: platform_group (mobile vs web), payer_group (payer vs free)

Run:  python ednet/ednet_train.py   (after ednet_features.py)
"""
import json
import sys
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
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config as C
sys.path.insert(0, str(C.BASE_DIR / "src"))
from fairness_metrics import fairness_summary, prepare_groups  # noqa: E402

warnings.filterwarnings("ignore")
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_XGB = False
    print("WARNING: xgboost not installed - using HistGradientBoosting instead.")

t0 = time.time()
R, FIG = C.RESULTS_DIR, C.FIGURES_DIR

# ------------------------------------------------------------------ 1. Data
df = pd.read_csv(C.FEATURES_CSV)
BEHAVIOUR = ["n_actions", "active_days", "active_span_hours", "actions_day0_1", "actions_day4_7",
             "trend_late_vs_early", "n_enter", "n_respond", "n_submit", "n_quit", "n_erase_choice",
             "n_audio", "n_video", "n_bundles", "n_lectures", "n_explanations", "n_sources",
             "mean_cursor_time_ms", "n_questions_answered", "accuracy", "n_parts_practised"]
ACCESS = ["share_mobile", "n_pay", "n_refund", "n_coupon"]
BEHAVIOUR = [c for c in BEHAVIOUR if df[c].notna().any()]  # drop features that are empty in KT4
EXPERIMENTS = {"A_behaviour": BEHAVIOUR, "B_behaviour_plus_access": BEHAVIOUR + ACCESS}
y = df[C.TARGET].values
print(f"Students: {len(df):,} | dropout rate: {y.mean():.1%}")

idx = np.arange(len(df))
train_idx, test_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=C.RANDOM_STATE)
fit_idx, val_idx = train_test_split(train_idx, test_size=0.2, stratify=y[train_idx], random_state=C.RANDOM_STATE)
print(f"Fit: {len(fit_idx):,}  Validation: {len(val_idx):,}  Test: {len(test_idx):,}")
pos_weight = (y[fit_idx] == 0).sum() / max((y[fit_idx] == 1).sum(), 1)


def prep(cols):
    return ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                                ("sc", StandardScaler())]), cols)])


def models():
    m = {
        "LogisticRegression (baseline)": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=100, min_samples_leaf=50, max_depth=16, max_samples=0.3,
                                               class_weight="balanced", n_jobs=-1, random_state=C.RANDOM_STATE),
    }
    m["XGBoost"] = (XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8,
                                  colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss",
                                  tree_method="hist", n_jobs=-1, random_state=C.RANDOM_STATE)
                    if HAS_XGB else HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                                   class_weight="balanced",
                                                                   random_state=C.RANDOM_STATE))
    return m


def best_threshold(yt, p):
    """Threshold that maximises BALANCED accuracy on validation (dropout is ~89% of students,
    so maximising plain F1 or accuracy would just predict 'dropout' for everyone)."""
    grid = np.arange(0.05, 0.96, 0.01)
    return float(grid[int(np.argmax([balanced_accuracy_score(yt, (p >= t).astype(int)) for t in grid]))])


def perf(yt, p, thr, pred=None):
    pred = (p >= thr).astype(int) if pred is None else pred
    tn, fp, fn, tp = confusion_matrix(yt, pred).ravel()
    return {"accuracy": accuracy_score(yt, pred), "balanced_accuracy": balanced_accuracy_score(yt, pred),
            "macro_f1": f1_score(yt, pred, average="macro"),
            "recall_stayers": recall_score(yt, pred, pos_label=0),
            "precision": precision_score(yt, pred, zero_division=0),
            "recall": recall_score(yt, pred), "f1": f1_score(yt, pred), "auc_roc": roc_auc_score(yt, p),
            "pr_auc": average_precision_score(yt, p), "TP": tp, "FP": fp, "FN": fn, "TN": tn}


test = df.iloc[test_idx].reset_index(drop=True)
y_test = y[test_idx]
groups = {a: prepare_groups(test[a], C.MIN_GROUP_SIZE) for a in C.SENSITIVE_ATTRIBUTES}


def audit(name, p, pred):
    rows, det = [], []
    for a, g in groups.items():
        s, t = fairness_summary(y_test, pred, p, g)
        rows.append({"setting": name, "attribute": a, **s})
        t.insert(0, "attribute", a); t.insert(0, "setting", name); det.append(t)
    return rows, det


# ------------------------------------------------------------------ 2. Train + evaluate all models
perf_rows, fair_rows, fair_det, fitted, probs = [], [], [], {}, {}
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=C.RANDOM_STATE)
cv_idx = np.random.default_rng(C.RANDOM_STATE).choice(train_idx, min(60000, len(train_idx)), replace=False)  # CV on a 60k sample (speed)
for exp, cols in EXPERIMENTS.items():
    X = df[cols]
    for name, model in models().items():
        pipe = Pipeline([("prep", prep(cols)), ("model", model)])
        cv_auc = cross_val_score(pipe, X.iloc[cv_idx], y[cv_idx], cv=cv, scoring="roc_auc")
        pipe.fit(X.iloc[fit_idx], y[fit_idx])
        thr = best_threshold(y[val_idx], pipe.predict_proba(X.iloc[val_idx])[:, 1])
        p = pipe.predict_proba(X.iloc[test_idx])[:, 1]
        key = f"{exp} | {name}"
        fitted[key], probs[key] = (pipe, thr, cols), p
        perf_rows.append({"experiment": exp, "model": name, "threshold": thr, **perf(y_test, p, thr),
                          "cv_auc_mean": cv_auc.mean(), "cv_auc_std": cv_auc.std()})
        r, d = audit(key, p, (p >= thr).astype(int)); fair_rows += r; fair_det += d
        print(f"{key:55s} F1={perf_rows[-1]['f1']:.3f} AUC={perf_rows[-1]['auc_roc']:.3f} "
              f"recall={perf_rows[-1]['recall']:.3f}  ({time.time() - t0:.0f}s)")
# Reference: a "model" that predicts dropout for everyone (shows why accuracy alone is misleading)
allp = np.ones(len(y_test))
perf_rows.append({"experiment": "reference", "model": "Predict everyone drops out", "threshold": 0.5,
                  **perf(y_test, np.full(len(y_test), y.mean()), 0.0, allp.astype(int)),
                  "cv_auc_mean": 0.5, "cv_auc_std": 0.0})
perf_df = pd.DataFrame(perf_rows)

# Effect of access/payment features (A vs B)
eff = []
for name in models():
    a, b = f"A_behaviour | {name}", f"B_behaviour_plus_access | {name}"
    pa, pb = (probs[a] >= fitted[a][1]).astype(int), (probs[b] >= fitted[b][1]).astype(int)
    eff.append({"model": name, "pct_predictions_changed": (pa != pb).mean() * 100,
                "mean_abs_prob_change": np.abs(probs[a] - probs[b]).mean()})
eff_df = pd.DataFrame(eff)

# ------------------------------------------------------------------ 3. Proposed: best A model + mitigation
a_rows = perf_df[perf_df.experiment == "A_behaviour"]
best_name = a_rows.sort_values("cv_auc_mean", ascending=False).iloc[0]["model"]
best_key = f"A_behaviour | {best_name}"
base_pipe, base_thr, cols = fitted[best_key]
X = df[cols]
base_p = probs[best_key]
print(f"\nProposed model = {best_key}")

mit_rows = []
for attr in C.SENSITIVE_ATTRIBUTES:
    a_fit = df[attr].iloc[fit_idx].astype(str).values
    w = np.ones(len(fit_idx))
    for av in np.unique(a_fit):
        for yv in (0, 1):
            m = (a_fit == av) & (y[fit_idx] == yv)
            if m.sum():
                w[m] = (a_fit == av).mean() * (y[fit_idx] == yv).mean() / m.mean()
    rw = Pipeline([("prep", prep(cols)), ("model", models()[best_name])])
    rw.fit(X.iloc[fit_idx], y[fit_idx], model__sample_weight=w)
    rw_thr = best_threshold(y[val_idx], rw.predict_proba(X.iloc[val_idx])[:, 1])
    rw_p = rw.predict_proba(X.iloc[test_idx])[:, 1]

    vp = base_pipe.predict_proba(X.iloc[val_idx])[:, 1]
    va = df[attr].iloc[val_idx].astype(str).values
    target_recall = recall_score(y[val_idx], (vp >= base_thr).astype(int))
    gthr = {}
    for av in np.unique(va):
        pos = vp[(va == av) & (y[val_idx] == 1)]
        gthr[av] = float(np.quantile(pos, 1 - target_recall)) if len(pos) else base_thr
    ta = test[attr].astype(str).values
    gt_pred = np.array([p >= gthr.get(a, base_thr) for p, a in zip(base_p, ta)]).astype(int)

    for method, p, pred in [("Baseline (no mitigation)", base_p, (base_p >= base_thr).astype(int)),
                            ("Reweighing", rw_p, (rw_p >= rw_thr).astype(int)),
                            ("Group thresholds", base_p, gt_pred)]:
        s, t = fairness_summary(y_test, pred, p, groups[attr])
        pf = perf(y_test, p, None, pred)
        mit_rows.append({"method": method, "attribute": attr, **{k: pf[k] for k in
                         ["accuracy", "balanced_accuracy", "macro_f1", "precision", "recall", "f1", "auc_roc"]}, **s})
        t.insert(0, "attribute", attr); t.insert(0, "setting", f"Mitigation | {method}"); fair_det.append(t)
mit_df = pd.DataFrame(mit_rows)

# Baseline vs proposed summary
base_key = "A_behaviour | LogisticRegression (baseline)"
comp = [{"approach": "Baseline: Logistic Regression", **{k: v for k, v in perf_rows[0].items()
         if k in ["accuracy", "balanced_accuracy", "macro_f1", "precision", "recall", "f1", "auc_roc", "pr_auc"]}}]
comp.append({"approach": f"Proposed: {best_name.replace(' (baseline)', '')}", **a_rows[a_rows.model == best_name]
             [["accuracy", "balanced_accuracy", "macro_f1", "precision", "recall", "f1", "auc_roc", "pr_auc"]].iloc[0].to_dict()})
for attr in C.SENSITIVE_ATTRIBUTES:
    sub = mit_df[(mit_df.attribute == attr) & (mit_df.method != "Baseline (no mitigation)")]
    best = sub.sort_values("EO_difference").iloc[0]
    comp.append({"approach": f"Proposed + {best['method']} ({attr})",
                 **best[["accuracy", "balanced_accuracy", "macro_f1", "precision", "recall", "f1", "auc_roc"]].to_dict()})
comp_df = pd.DataFrame(comp)
fs = pd.DataFrame(fair_rows)
for i, r in comp_df.iterrows():
    key = base_key if i == 0 else best_key
    for attr in C.SENSITIVE_ATTRIBUTES:
        if i < 2:
            comp_df.loc[i, f"DP_ratio_{attr}"] = fs[(fs.setting == key) & (fs.attribute == attr)].DP_ratio.iloc[0]
            comp_df.loc[i, f"EO_diff_{attr}"] = fs[(fs.setting == key) & (fs.attribute == attr)].EO_difference.iloc[0]
        elif attr in r["approach"]:
            m = mit_df[(mit_df.attribute == attr) & (mit_df.method == r["approach"].split("+ ")[1].split(" (")[0])].iloc[0]
            comp_df.loc[i, f"DP_ratio_{attr}"], comp_df.loc[i, f"EO_diff_{attr}"] = m.DP_ratio, m.EO_difference

# ------------------------------------------------------------------ 4. Save
perf_df.to_csv(R / "model_comparison.csv", index=False)
fs.to_csv(R / "fairness_summary.csv", index=False)
pd.concat(fair_det).to_csv(R / "fairness_by_group.csv", index=False)
eff_df.to_csv(R / "access_feature_effect.csv", index=False)
mit_df.to_csv(R / "mitigation.csv", index=False)
comp_df.to_csv(R / "baseline_vs_proposed.csv", index=False)

joblib.dump({"pipeline": base_pipe, "threshold": base_thr, "features": cols, "name": best_key},
            C.MODELS_DIR / "final_model.pkl")
(R / "summary.json").write_text(json.dumps({
    "n_students": int(len(df)), "dropout_rate": float(y.mean()), "n_test": int(len(test_idx)),
    "best_model": best_key, "features_A": BEHAVIOUR, "access_features_B": ACCESS,
    "xgboost_available": HAS_XGB, "runtime_seconds": round(time.time() - t0, 1)}, indent=2))

# Figures: ROC curves + confusion matrices (baseline vs proposed)
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, exp in zip(axes, EXPERIMENTS):
    for k, p in probs.items():
        if k.startswith(exp):
            fpr, tpr, _ = roc_curve(y_test, p)
            ax.plot(fpr, tpr, label=f"{k.split(' | ')[1]} (AUC={roc_auc_score(y_test, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_title(exp); ax.set_xlabel("False positive rate"); ax.legend(loc="lower right")
axes[0].set_ylabel("True positive rate")
plt.tight_layout(); plt.savefig(FIG / "roc_curves.png", dpi=150); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, (title, key) in zip(axes, [("Baseline: Logistic Regression", base_key), (f"Proposed: {best_name}", best_key)]):
    ConfusionMatrixDisplay(confusion_matrix(y_test, (probs[key] >= fitted[key][1]).astype(int)),
                           display_labels=["stayed", "dropout"]).plot(ax=ax, colorbar=False, cmap="Blues", values_format=",")
    ax.set_title(title)
plt.tight_layout(); plt.savefig(FIG / "confusion_matrices.png", dpi=150); plt.close()

pd.set_option("display.width", 220)
print("\n=== Model comparison ===\n", perf_df.drop(columns=["TP", "FP", "FN", "TN"]).round(3).to_string(index=False))
print("\n=== Baseline vs proposed ===\n", comp_df.round(3).to_string(index=False))
print("\n=== Effect of access/payment features (A vs B) ===\n", eff_df.round(3).to_string(index=False))
print("\n=== Mitigation ===\n", mit_df.round(3).to_string(index=False))
print(f"\nDone in {time.time() - t0:.1f}s. Results in {R}")
