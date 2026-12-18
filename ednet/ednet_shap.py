"""
STEP 4 (explainability) - SHAP explanations for the proposed EdNet model.

Outputs (ednet_output/results): shap_importance.csv, shap_risk_protective.csv, shap_students.csv
        (ednet_output/figures): shap_summary.png, shap_bar.png
Run:  python ednet/ednet_shap.py   (after ednet_train.py)
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

import config as C

N_EXPLAIN, N_BACKGROUND = 2000, 300
b = joblib.load(C.MODELS_DIR / "final_model.pkl")
pipe, thr, cols = b["pipeline"], b["threshold"], b["features"]
prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
print("Explaining:", b["name"])

df = pd.read_csv(C.FEATURES_CSV)
y = df[C.TARGET].values
idx = np.arange(len(df))
train_idx, test_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=C.RANDOM_STATE)

rng = np.random.default_rng(C.RANDOM_STATE)
background = prep.transform(df.iloc[rng.choice(train_idx, N_BACKGROUND, replace=False)][cols])
rows = df.iloc[test_idx].sample(n=min(N_EXPLAIN, len(test_idx)), random_state=C.RANDOM_STATE)
X = prep.transform(rows[cols])

sv = shap.Explainer(model, background, feature_names=cols)(X)
vals = sv.values
if vals.ndim == 3:
    vals = vals[:, :, 1]
    sv = shap.Explanation(vals, sv.base_values[:, 1], data=X, feature_names=cols)

imp = pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(vals).mean(0), "mean_shap": vals.mean(0)}) \
        .sort_values("mean_abs_shap", ascending=False)
imp.to_csv(C.RESULTS_DIR / "shap_importance.csv", index=False)
pd.DataFrame({"feature": cols, "risk_contribution": np.where(vals > 0, vals, 0).mean(0),
              "protective_contribution": np.where(vals < 0, vals, 0).mean(0)}) \
  .to_csv(C.RESULTS_DIR / "shap_risk_protective.csv", index=False)

p = pipe.predict_proba(rows[cols])[:, 1]
pred = (p >= thr).astype(int)
st = pd.DataFrame(vals, columns=[f"shap::{c}" for c in cols])
st.insert(0, "user_id", rows["user_id"].values)
st.insert(1, "dropout_true", rows[C.TARGET].values)
st.insert(2, "dropout_prob", p)
st.insert(3, "predicted", pred)
st["flag_ambiguous"] = np.abs(p - thr) < 0.05
st["flag_confident_wrong"] = (pred != rows[C.TARGET].values) & (np.maximum(p, 1 - p) > 0.8)
tot = np.abs(vals).sum(1)
st["flag_anomalous"] = tot > np.quantile(tot, 0.95)
for c in C.SENSITIVE_ATTRIBUTES + cols:
    st[f"value::{c}"] = rows[c].values
st.to_csv(C.RESULTS_DIR / "shap_students.csv", index=False)

shap.plots.beeswarm(sv, max_display=15, show=False)
plt.tight_layout(); plt.savefig(C.FIGURES_DIR / "shap_summary.png", dpi=150, bbox_inches="tight"); plt.close()
shap.plots.bar(sv, max_display=15, show=False)
plt.tight_layout(); plt.savefig(C.FIGURES_DIR / "shap_bar.png", dpi=150, bbox_inches="tight"); plt.close()
print(imp.head(15).round(4).to_string(index=False))
print(f"Flags -> ambiguous {st.flag_ambiguous.sum()}, confident wrong {st.flag_confident_wrong.sum()}, "
      f"anomalous {st.flag_anomalous.sum()}")
