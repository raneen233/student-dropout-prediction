"""Settings for the EdNet KT4 version of the project."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Raw data location on the EC2 machine (downloaded with gdown, then unzipped)
EDNET_DIR = Path.home() / "ednet"
KT4_DIR = EDNET_DIR / "kt4" / "KT4"            # 297,915 files: u1.csv, u2.csv, ...
CONTENTS_DIR = EDNET_DIR / "contents"          # questions.csv, lectures.csv, payment_items.csv, coupons.csv

# Parquet versions (partitioned by year_month)
PARQUET_RAW = EDNET_DIR / "parquet" / "kt4_raw"
PARQUET_CLEAN = EDNET_DIR / "parquet" / "kt4_clean"

# Outputs (synced to S3)
OUT_DIR = BASE_DIR / "ednet_output"
RESULTS_DIR = OUT_DIR / "results"
FIGURES_DIR = OUT_DIR / "figures"
MODELS_DIR = OUT_DIR / "models"
FEATURES_CSV = OUT_DIR / "features.csv"
for d in (OUT_DIR, RESULTS_DIR, FIGURES_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---- Problem definition ----
OBS_DAYS = 7          # features use only each student's first 7 days
DROPOUT_DAYS = 30     # dropout = no activity at all after day 30
FOLLOWUP_DAYS = 60    # only students who joined >= 60 days before the data ends (so we can see day 30+)

VALID_ACTIONS = ["enter", "respond", "submit", "quit", "erase_choice", "undo_erase_choice",
                 "play_audio", "pause_audio", "play_video", "pause_video",
                 "pay", "refund", "enroll_coupon"]

TARGET = "dropout"
RANDOM_STATE = 42

# Fairness groups (EdNet has no demographics): never used as model inputs in experiment A
SENSITIVE_ATTRIBUTES = ["platform_group", "payer_group"]
MIN_GROUP_SIZE = 30
