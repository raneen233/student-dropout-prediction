"""
STEP 7 - Streamlit dashboard: Explainable and Fair Student Dropout Prediction (OULAD, day 28).

Run locally or on EC2:   streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0
Reads the files written by train_evaluate.py and explain_shap.py in results/.
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"
DATA = BASE / "data" / "processed" / "training_dataset_day28.csv"

st.set_page_config(page_title="Fair & Explainable Dropout Prediction", layout="wide")


@st.cache_data
def load(name):
    path = RES / name
    return pd.read_csv(path) if path.exists() else None


summary = json.loads((RES / "summary.json").read_text()) if (RES / "summary.json").exists() else {}
page = st.sidebar.radio("Page", ["Overview", "Model performance", "Fairness audit",
                                 "Bias mitigation", "Explainability", "Student explainer"])
st.sidebar.caption("Data: OULAD, prediction made at day 28 of the course.")

# ------------------------------------------------------------------ Overview
if page == "Overview":
    st.title("Explainable and Fair Student Dropout Prediction")
    df = pd.read_csv(DATA, na_values=["?"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Student-course records", f"{len(df):,}")
    c2.metric("Dropout rate", f"{df.dropout.mean():.1%}")
    c3.metric("Modules", df.code_module.nunique())
    c4.metric("Best model", summary.get("best_model", "-").split(" | ")[-1])

    attr = st.selectbox("Dropout rate by", ["gender", "disability", "age_band", "imd_band",
                                            "highest_education", "code_module", "region"])
    rate = df.groupby(attr, dropna=False)["dropout"].agg(["mean", "size"]).reset_index()
    rate[attr] = rate[attr].astype(str)
    st.plotly_chart(px.bar(rate, x=attr, y="mean", hover_data=["size"],
                           labels={"mean": "Dropout rate"}), use_container_width=True)

    st.subheader("Early activity (clicks in days 0-28) vs outcome")
    st.plotly_chart(px.box(df, x="dropout", y="sum_click", points=False, log_y=True,
                           labels={"dropout": "Dropped out (1) / stayed (0)"}),
                    use_container_width=True)

# ------------------------------------------------------------------ Model performance
elif page == "Model performance":
    st.title("Model performance")
    perf = load("model_comparison.csv")
    st.caption("A = study features only (no demographics).  B = study + demographic features.")
    st.dataframe(perf.round(3), use_container_width=True)
    metric = st.selectbox("Metric", ["f1", "recall", "precision", "auc_roc", "pr_auc", "accuracy"])
    st.plotly_chart(px.bar(perf, x="model", y=metric, color="experiment", barmode="group"),
                    use_container_width=True)
    roc = RES / "figures" / "roc_curves.png"
    if roc.exists():
        st.image(str(roc), caption="ROC curves on the test set")
    eff = load("demographic_effect.csv")
    if eff is not None:
        st.subheader("How much do demographic features change predictions? (A vs B)")
        st.dataframe(eff.round(3), use_container_width=True)

# ------------------------------------------------------------------ Fairness audit
elif page == "Fairness audit":
    st.title("Fairness audit")
    fs, fg = load("fairness_summary.csv"), load("fairness_by_group.csv")
    setting = st.selectbox("Model", fs.setting.unique())
    attr = st.selectbox("Sensitive attribute", fs.attribute.unique())
    row = fs[(fs.setting == setting) & (fs.attribute == attr)].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Demographic parity ratio", f"{row.DP_ratio:.3f}",
              "OK (>= 0.8)" if row.DP_ratio >= 0.8 else "Below 0.8", delta_color="off")
    c2.metric("Equalized odds difference", f"{row.EO_difference:.3f}")
    c3.metric("Recall gap", f"{row.recall_gap:.3f}")
    c4.metric("ABROCA", f"{row.ABROCA:.3f}")
    groups = fg[(fg.setting == setting) & (fg.attribute == attr)]
    st.dataframe(groups.drop(columns=["setting", "attribute"]).round(3), use_container_width=True)
    long = groups.melt(id_vars="group", value_vars=["actual_dropout_rate", "selection_rate",
                                                    "recall_TPR", "FPR"])
    st.plotly_chart(px.bar(long, x="group", y="value", color="variable", barmode="group"),
                    use_container_width=True)

    st.subheader("Demographic parity ratio across all models")
    pivot = fs[fs.attribute == attr][["setting", "DP_ratio", "EO_difference", "ABROCA"]]
    st.dataframe(pivot.round(3), use_container_width=True)

# ------------------------------------------------------------------ Bias mitigation
elif page == "Bias mitigation":
    st.title("Bias mitigation")
    mit = load("mitigation.csv")
    st.caption(f"Applied to {summary.get('best_model', '')} for attribute "
               f"'{mit.attribute.iloc[0]}'.")
    st.dataframe(mit.round(3), use_container_width=True)
    st.plotly_chart(px.scatter(mit, x="f1", y="EO_difference", text="method", size_max=12,
                               labels={"f1": "F1 (higher = more accurate)",
                                       "EO_difference": "Equalized odds diff. (lower = fairer)"}),
                    use_container_width=True)

# ------------------------------------------------------------------ Explainability
elif page == "Explainability":
    st.title("What drives the predictions? (SHAP)")
    imp = load("shap_importance.csv")
    if imp is None:
        st.warning("Run src/explain_shap.py first.")
    else:
        top = imp.head(15).iloc[::-1]
        st.plotly_chart(px.bar(top, x="mean_abs_shap", y="feature", orientation="h",
                               title="Global importance (mean |SHAP|)"), use_container_width=True)
        rp = load("shap_risk_protective.csv")
        c1, c2 = st.columns(2)
        c1.subheader("Top risk factors")
        c1.dataframe(rp.nlargest(10, "risk_contribution")[["feature", "risk_contribution"]].round(4))
        c2.subheader("Top protective factors")
        c2.dataframe(rp.nsmallest(10, "protective_contribution")[["feature", "protective_contribution"]].round(4))
        for f in ["shap_summary.png"]:
            p = RES / "figures" / f
            if p.exists():
                st.image(str(p))

# ------------------------------------------------------------------ Student explainer
elif page == "Student explainer":
    st.title("Explain one student's prediction")
    s = load("shap_students.csv")
    if s is None:
        st.warning("Run src/explain_shap.py first.")
    else:
        filt = st.radio("Show", ["All", "Predicted dropouts", "Needs human review"], horizontal=True)
        view = s
        if filt == "Predicted dropouts":
            view = s[s.predicted == 1]
        elif filt == "Needs human review":
            view = s[s.flag_ambiguous | s.flag_confident_wrong | s.flag_anomalous]
        labels = (view.id_student.astype(str) + " - " + view.code_module + " " + view.code_presentation)
        choice = st.selectbox("Student", labels.index, format_func=lambda i: labels[i])
        r = s.loc[choice]

        c1, c2, c3 = st.columns(3)
        c1.metric("Dropout probability", f"{r.dropout_prob:.1%}")
        c2.metric("Prediction", "At risk" if r.predicted else "Not at risk")
        c3.metric("Actual outcome", "Dropped out" if r.dropout_true else "Stayed")
        flags = [n for n, f in [("ambiguous (near threshold)", r.flag_ambiguous),
                                ("confident but wrong", r.flag_confident_wrong),
                                ("unusual explanation", r.flag_anomalous)] if f]
        if flags:
            st.warning("Flag for human review: " + ", ".join(flags))

        shap_cols = [c for c in s.columns if c.startswith("shap::")]
        contrib = pd.DataFrame({"feature": [c[6:] for c in shap_cols],
                                "shap": r[shap_cols].astype(float).values})
        contrib = contrib.reindex(contrib.shap.abs().sort_values(ascending=False).index).head(12)
        contrib["direction"] = contrib.shap.apply(lambda v: "raises risk" if v > 0 else "lowers risk")
        st.plotly_chart(px.bar(contrib.iloc[::-1], x="shap", y="feature", color="direction",
                               orientation="h", color_discrete_map={"raises risk": "#d62728",
                                                                    "lowers risk": "#2ca02c"}),
                        use_container_width=True)
        vals = {c[7:]: r[c] for c in s.columns if c.startswith("value::")}
        st.subheader("Student data")
        st.dataframe(pd.DataFrame(vals.items(), columns=["field", "value"]).astype(str),
                     use_container_width=True)
