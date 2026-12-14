"""
STEP 3 (big-data part) - Build day-28 behaviour features with PySpark.

Reads the raw OULAD click logs (studentVle.csv, ~10 million rows) and assessment
files, and aggregates them per student-course using only information available
by day 28 of the course. Output: data/processed/spark_day28_features.csv

Run:  python src/spark_build_features.py
"""
import time
from pyspark.sql import SparkSession, functions as F

from config import RAW_DIR, SPARK_FEATURES

KEYS = ["code_module", "code_presentation", "id_student"]
CUTOFF = 28
TOP_ACTIVITY_TYPES = ["resource", "oucontent", "forumng", "quiz"]

start = time.time()
spark = (
    SparkSession.builder
    .appName("OULAD-day28-features")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")


def read(name):
    return spark.read.csv(str(RAW_DIR / name), header=True, inferSchema=True, nullValue="?")


student_vle = read("studentVle.csv")
vle = read("vle.csv").select("id_site", "code_module", "code_presentation", "activity_type")
assessments = read("assessments.csv")
student_assessment = read("studentAssessment.csv")

print(f"studentVle rows: {student_vle.count():,}  partitions: {student_vle.rdd.getNumPartitions()}")

# ---------- 1. Click features (only days <= 28) ----------
clicks = (
    student_vle.filter(F.col("date") <= CUTOFF)
    .join(vle, on=["id_site", "code_module", "code_presentation"], how="left")
    .withColumn("week", F.when(F.col("date") < 0, F.lit(0))
                .otherwise(F.floor(F.col("date") / 7) + 1))
)

agg_exprs = [
    F.sum(F.when(F.col("date") < 0, F.col("sum_click")).otherwise(0)).alias("clicks_before_start"),
    F.countDistinct(F.when(F.col("date") >= 0, F.col("date"))).alias("active_days_0_28"),
    F.countDistinct("activity_type").alias("n_activity_types"),
]
for w in range(1, 5):
    agg_exprs.append(
        F.sum(F.when(F.col("week") == w, F.col("sum_click")).otherwise(0)).alias(f"clicks_week{w}")
    )
for t in TOP_ACTIVITY_TYPES:
    agg_exprs.append(
        F.sum(F.when((F.col("activity_type") == t) & (F.col("date") >= 0), F.col("sum_click"))
              .otherwise(0)).alias(f"clicks_{t}")
    )

click_features = clicks.groupBy(KEYS).agg(*agg_exprs)

# ---------- 2. Assessment features (submitted by day 28) ----------
assess = (
    student_assessment.join(
        assessments.select("id_assessment", "code_module", "code_presentation",
                           F.col("date").alias("deadline")),
        on="id_assessment", how="left")
    .filter(F.col("date_submitted") <= CUTOFF)
)
assess_features = assess.groupBy(KEYS).agg(
    F.count("*").alias("n_assess_submitted_28"),
    F.avg("score").alias("avg_score_28"),
    F.sum(F.when(F.col("date_submitted") > F.col("deadline"), 1).otherwise(0)).alias("n_late_28"),
)

# ---------- 3. Combine and save ----------
features = click_features.join(assess_features, on=KEYS, how="full_outer")
count_cols = [c for c in features.columns if c not in KEYS + ["avg_score_28"]]
features = features.fillna(0, subset=count_cols)   # no activity = 0; avg_score stays missing

out = features.toPandas()          # small result (~30k rows) -> safe to collect
out.to_csv(SPARK_FEATURES, index=False)

print(f"Feature rows: {len(out):,}  columns: {out.shape[1]}")
print(f"Saved to {SPARK_FEATURES}")
print(f"Spark job finished in {time.time() - start:.1f} s")
spark.stop()
