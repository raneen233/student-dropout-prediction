"""
STEP 7 - Streamlit dashboard for the EdNet KT4 version.

Run on EC2:  streamlit run dashboard/ednet_app.py --server.port 8501 --server.address 0.0.0.0
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

OUT = Path(__file__).resolve().parent.parent / "ednet_output"
RES, FIG = OUT / "results", OUT / "figures"

st.set_page_config(page_title="EdNet: Fair & Explainable Dropout Prediction", layout="wide")


@st.cache_data(ttl=60)
def load(name):
    p = RES / name
    return pd.read_csv(p) if p.exists() else None


def image(name, caption=None):
    p = FIG / name
    if p.exists():
        st.image(str(p), caption=caption)


summary = json.loads((RES / "summary.json").read_text()) if (RES / "summary.json").exists() else {}
page = st.sidebar.radio("Page", ["Overview & EDA", "Data quality", "Model performance", "Fairness audit",
                                 "Bias mitigation", "Explainability", "Student explainer"])
st.sidebar.caption("Data: EdNet KT4 (Riiid). Prediction from each student's first 7 days; "
                   "dropout = no activity after day 30.")

if page == "Overview & EDA":
    st.title("Explainable and Fair Student Dropout Prediction (EdNet KT4)")
    lab, dq = load("label_summary.csv"), load("data_quality_report.csv")
    c1, c2, c3, c4 = st.columns(4)
    if dq is not None:
        c1.metric("Raw actions", f"{int(dq.rows.iloc[0]):,}")
    if lab is not None:
        c2.metric("Students in dataset", f"{int(lab.all_students[0]):,}")
        c3.metric("Students modelled", f"{int(lab.eligible_students[0]):,}")
        c4.metric("Dropout rate", f"{lab.dropout_rate[0]:.1%}")
    for f, cap in [("eda_actions_by_type.png", None), ("eda_activity_by_month.png", None),
                   ("eda_actions_by_hour.png", None), ("eda_actions_per_student.png", None),
                   ("eda_dropout_rates.png", None), ("eda_features_by_outcome.png", None),
                   ("eda_correlation.png", None)]:
        image(f, cap)

elif page == "Data quality":
    st.title("Data quality and cleaning (PySpark)")
    dq = load("data_quality_report.csv")
    if dq is not None:
        st.dataframe(dq, use_container_width=True)
    stats = load("eda_descriptive_stats.csv")
    if stats is not None:
        st.subheader("Descriptive statistics of the model features")
        st.dataframe(stats.round(3), use_container_width=True)

elif page == "Model performance":
    st.title("Baseline vs proposed models")
    comp = load("baseline_vs_proposed.csv")
    if comp is not None:
        st.subheader("Baseline vs proposed (accuracy and fairness)")
        st.dataframe(comp.round(3), use_container_width=True)
    perf = load("model_comparison.csv")
    st.caption("A = learning behaviour only. B = behaviour + platform and payment information.")
    st.dataframe(perf.round(3), use_container_width=True)
    metric = st.selectbox("Metric", ["f1", "recall", "precision", "auc_roc", "pr_auc", "accuracy"])
    st.plotly_chart(px.bar(perf, x="model", y=metric, color="experiment", barmode="group"),
                    use_container_width=True)
    image("confusion_matrices.png", "Confusion matrices on the test set")
    image("roc_curves.png", "ROC curves on the test set")
    eff = load("access_feature_effect.csv")
    if eff is not None:
        st.subheader("How much do platform/payment features change predictions? (A vs B)")
        st.dataframe(eff.round(3), use_container_width=True)

elif page == "Fairness audit":
    st.title("Fairness audit")
    fs, fg = load("fairness_summary.csv"), load("fairness_by_group.csv")
    setting = st.selectbox("Model", fs.setting.unique())
    attr = st.selectbox("Group", fs.attribute.unique())
    row = fs[(fs.setting == setting) & (fs.attribute == attr)].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Demographic parity ratio", f"{row.DP_ratio:.3f}",
              "OK (>= 0.8)" if row.DP_ratio >= 0.8 else "Below 0.8", delta_color="off")
    c2.metric("Equalized odds difference", f"{row.EO_difference:.3f}")
    c3.metric("Recall gap", f"{row.recall_gap:.3f}")
    c4.metric("ABROCA", f"{row.ABROCA:.3f}")
    g = fg[(fg.setting == setting) & (fg.attribute == attr)]
    st.dataframe(g.drop(columns=["setting", "attribute"]).round(3), use_container_width=True)
    long = g.melt(id_vars="group", value_vars=["actual_dropout_rate", "selection_rate", "recall_TPR", "FPR"])
    st.plotly_chart(px.bar(long, x="group", y="value", color="variable", barmode="group"), use_container_width=True)
    st.subheader("All models")
    st.dataframe(fs[fs.attribute == attr][["setting", "DP_ratio", "EO_difference", "ABROCA"]].round(3),
                 use_container_width=True)

elif page == "Bias mitigation":
    st.title("Bias mitigation")
    mit = load("mitigation.csv")
    attr = st.selectbox("Group", mit.attribute.unique())
    m = mit[mit.attribute == attr]
    st.caption(f"Applied to {summary.get('best_model', '')}.")
    st.dataframe(m.round(3), use_container_width=True)
    st.plotly_chart(px.scatter(m, x="f1", y="EO_difference", text="method",
                               labels={"f1": "F1 (higher = more accurate)",
                                       "EO_difference": "Equalized odds diff. (lower = fairer)"}),
                    use_container_width=True)

elif page == "Explainability":
    st.title("What drives the predictions? (SHAP)")
    imp = load("shap_importance.csv")
    if imp is None:
        st.warning("Run ednet/ednet_shap.py first.")
    else:
        st.plotly_chart(px.bar(imp.head(15).iloc[::-1], x="mean_abs_shap", y="feature", orientation="h",
                               title="Global importance (mean |SHAP|)"), use_container_width=True)
        rp = load("shap_risk_protective.csv")
        c1, c2 = st.columns(2)
        c1.subheader("Top risk factors")
        c1.dataframe(rp.nlargest(10, "risk_contribution")[["feature", "risk_contribution"]].round(4))
        c2.subheader("Top protective factors")
        c2.dataframe(rp.nsmallest(10, "protective_contribution")[["feature", "protective_contribution"]].round(4))
        image("shap_summary.png")

elif page == "Student explainer":
    st.title("Explain one student's prediction")
    s = load("shap_students.csv")
    if s is None:
        st.warning("Run ednet/ednet_shap.py first.")
    else:
        filt = st.radio("Show", ["All", "Predicted dropouts", "Needs human review"], horizontal=True)
        view = s if filt == "All" else (s[s.predicted == 1] if filt == "Predicted dropouts"
                                        else s[s.flag_ambiguous | s.flag_confident_wrong | s.flag_anomalous])
        choice = st.selectbox("Student", view.index, format_func=lambda i: f"user {int(s.loc[i, 'user_id'])}")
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
        cols = [c for c in s.columns if c.startswith("shap::")]
        con = pd.DataFrame({"feature": [c[6:] for c in cols], "shap": r[cols].astype(float).values})
        con = con.reindex(con.shap.abs().sort_values(ascending=False).index).head(12)
        con["direction"] = con.shap.apply(lambda v: "raises risk" if v > 0 else "lowers risk")
        st.plotly_chart(px.bar(con.iloc[::-1], x="shap", y="feature", color="direction", orientation="h",
                               color_discrete_map={"raises risk": "#d62728", "lowers risk": "#2ca02c"}),
                        use_container_width=True)
        vals = {c[7:]: r[c] for c in s.columns if c.startswith("value::")}
        st.dataframe(pd.DataFrame(vals.items(), columns=["field", "value"]).astype(str), use_container_width=True)
