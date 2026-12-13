"""Fairness metrics used in the project (implemented by hand so every formula is visible).

- Demographic Parity ratio  (Cohausz et al. 2024)  : min selection rate / max selection rate (>= 0.8 is OK)
- Equalized Odds difference (Idowu 2024)           : max gap in TPR or FPR between groups (0 = fair)
- Equal Opportunity gap / recall per group (Bettahi et al. 2025): gap in recall (TPR) between groups
- ABROCA (Gardner et al. 2019, reviewed in Idowu 2024): area between group ROC curves (0 = fair)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve


def prepare_groups(series, min_size):
    """Turn a sensitive column into clean group labels; merge tiny groups into 'Other'."""
    s = series.astype("object").fillna("Missing").astype(str)
    counts = s.value_counts()
    small = counts[counts < min_size].index
    return s.where(~s.isin(small), "Other")


def group_table(y_true, y_pred, y_prob, groups):
    rows = []
    for g in sorted(groups.unique()):
        m = (groups == g).values
        yt, yp = y_true[m], y_pred[m]
        tp = int(((yt == 1) & (yp == 1)).sum()); fn = int(((yt == 1) & (yp == 0)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum()); tn = int(((yt == 0) & (yp == 0)).sum())
        rows.append({
            "group": g, "n": int(m.sum()),
            "actual_dropout_rate": yt.mean(),
            "selection_rate": yp.mean(),
            "recall_TPR": tp / (tp + fn) if tp + fn else np.nan,
            "FNR": fn / (tp + fn) if tp + fn else np.nan,
            "FPR": fp / (fp + tn) if fp + tn else np.nan,
            "precision": tp / (tp + fp) if tp + fp else np.nan,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        })
    return pd.DataFrame(rows)


def abroca(y_true, y_prob, groups):
    """Max ABROCA between the largest group and every other group."""
    grid = np.linspace(0, 1, 1001)
    ref = groups.value_counts().index[0]

    def interp_roc(mask):
        yt = y_true[mask]
        if len(np.unique(yt)) < 2:
            return None
        fpr, tpr, _ = roc_curve(yt, y_prob[mask])
        return np.interp(grid, fpr, tpr)

    ref_roc = interp_roc((groups == ref).values)
    values = []
    for g in groups.unique():
        if g == ref:
            continue
        roc_g = interp_roc((groups == g).values)
        if ref_roc is not None and roc_g is not None:
            values.append(np.trapezoid(np.abs(ref_roc - roc_g), grid))
    return max(values) if values else np.nan


def fairness_summary(y_true, y_pred, y_prob, groups):
    t = group_table(y_true, y_pred, y_prob, groups)
    sel = t["selection_rate"]
    return {
        "DP_ratio": sel.min() / sel.max() if sel.max() > 0 else np.nan,
        "EO_difference": max(t["recall_TPR"].max() - t["recall_TPR"].min(),
                             t["FPR"].max() - t["FPR"].min()),
        "recall_gap": t["recall_TPR"].max() - t["recall_TPR"].min(),
        "FNR_gap": t["FNR"].max() - t["FNR"].min(),
        "ABROCA": abroca(y_true, y_prob, groups),
        "worst_recall_group": t.loc[t["recall_TPR"].idxmin(), "group"],
    }, t
