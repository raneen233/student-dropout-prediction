"""Shared settings for steps 4-7 (modeling, fairness, explainability, dashboard)."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

for d in (PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)

BASE_DATASET = PROCESSED_DIR / "training_dataset_day28.csv"      # from your friend (steps 1-3)
SPARK_FEATURES = PROCESSED_DIR / "spark_day28_features.csv"       # from spark_build_features.py (optional)

TARGET = "dropout"
GROUP_COL = "id_student"
RANDOM_STATE = 42

# ---- Feature groups (definitions follow Cohausz et al., 2024) ----
# Study-related / course features (allowed in every model)
STUDY_CATEGORICAL = ["code_module", "code_presentation"]
STUDY_NUMERICAL = ["num_of_prev_attempts", "studied_credits", "date_registration", "sum_click"]

# Extra behaviour features built with PySpark (used only if the file exists)
SPARK_NUMERICAL = [
    "clicks_before_start", "active_days_0_28", "clicks_week1", "clicks_week2",
    "clicks_week3", "clicks_week4", "n_activity_types", "clicks_resource",
    "clicks_oucontent", "clicks_forumng", "clicks_quiz",
    "n_assess_submitted_28", "avg_score_28", "n_late_28",
]

# Demographic features the model MAY use in experiment B (removed in experiment A)
DEMOGRAPHIC_CATEGORICAL = ["highest_education", "imd_band", "age_band"]

# Sensitive attributes we audit for fairness (never used as model inputs)
SENSITIVE_ATTRIBUTES = ["gender", "disability", "age_band", "imd_band", "highest_education"]

# Attribute used for bias mitigation (largest dropout gap in the data: 26.1% vs 17.5%)
MITIGATION_ATTRIBUTE = "disability"

# Groups smaller than this in the test set are merged into "Other" for fairness metrics
MIN_GROUP_SIZE = 30
