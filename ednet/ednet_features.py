"""
STEPS 2 + 3 - Dropout labels, first-7-days features and EDA aggregates with PySpark.

Dropout definition:
  - Each student's day 0 = their first action.
  - dropout = 1 if the student has NO action after day 30, else 0.
  - Only students whose day 0 is at least 60 days before the end of the data are kept,
    so every kept student can be observed after day 30.
Features use ONLY actions from days 0-7 (early warning).

Outputs (ednet_output/):
  features.csv                       one row per student (model input)
  results/eda_*.csv                  aggregates for the EDA charts
  results/label_summary.csv

Run:  python ednet/ednet_features.py   (after ednet_ingest_clean.py)
"""
import time

from pyspark import StorageLevel
from pyspark.sql import SparkSession, functions as F

import config as C

t0 = time.time()
spark = (
    SparkSession.builder.appName("EdNet-KT4-features")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "400")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")
DAY_MS = 86_400_000


def say(msg):
    print(f"[{time.time() - t0:7.1f}s] {msg}")


ev = spark.read.parquet(str(C.PARQUET_CLEAN))

# ------------------------------------------------------------------ 1. EDA aggregates (whole dataset)
ev.groupBy("action_type").count().orderBy(F.desc("count")).toPandas() \
  .to_csv(C.RESULTS_DIR / "eda_actions_by_type.csv", index=False)
ev.groupBy("year_month").agg(F.count("*").alias("actions"), F.countDistinct("user_id").alias("active_students")) \
  .orderBy("year_month").toPandas().to_csv(C.RESULTS_DIR / "eda_activity_by_month.csv", index=False)
ev.groupBy("platform").agg(F.count("*").alias("actions"), F.countDistinct("user_id").alias("students")) \
  .toPandas().to_csv(C.RESULTS_DIR / "eda_actions_by_platform.csv", index=False)
ev.groupBy("source").count().orderBy(F.desc("count")).toPandas() \
  .to_csv(C.RESULTS_DIR / "eda_actions_by_source.csv", index=False)
ev.withColumn("hour", F.hour("event_time")).groupBy("hour").count().orderBy("hour").toPandas() \
  .to_csv(C.RESULTS_DIR / "eda_actions_by_hour.csv", index=False)
say("EDA aggregates saved")

# ------------------------------------------------------------------ 2. Per-student summary + label
data_end = ev.agg(F.max("timestamp")).first()[0]
users = ev.groupBy("user_id").agg(
    F.min("timestamp").alias("first_ts"),
    F.max("timestamp").alias("last_ts"),
    F.count("*").alias("total_actions"),
    F.countDistinct(F.to_date("event_time")).alias("total_active_days"),
)
users = users.withColumn("dropout", (F.col("last_ts") < F.col("first_ts") + C.DROPOUT_DAYS * DAY_MS).cast("int")) \
             .withColumn("eligible", F.col("first_ts") <= F.lit(data_end) - C.FOLLOWUP_DAYS * DAY_MS)
users.persist(StorageLevel.DISK_ONLY)
users.drop("first_ts", "last_ts").toPandas().to_csv(C.RESULTS_DIR / "eda_student_summary.csv", index=False)

n_all = users.count()
eligible = users.filter("eligible").select("user_id", "first_ts", "dropout")
n_elig = eligible.count()
rate = eligible.agg(F.avg("dropout")).first()[0]
say(f"Students: {n_all:,} | eligible (joined >= {C.FOLLOWUP_DAYS} days before data end): {n_elig:,} | dropout rate {rate:.1%}")
spark.createDataFrame([(n_all, n_elig, float(rate), C.OBS_DAYS, C.DROPOUT_DAYS, C.FOLLOWUP_DAYS)],
                      ["all_students", "eligible_students", "dropout_rate", "obs_days", "dropout_days", "followup_days"]) \
     .toPandas().to_csv(C.RESULTS_DIR / "label_summary.csv", index=False)

# ------------------------------------------------------------------ 3. First-7-days events
early = (
    ev.join(F.broadcast(eligible), "user_id")
    .filter(F.col("timestamp") < F.col("first_ts") + C.OBS_DAYS * DAY_MS)
    .withColumn("day", F.floor((F.col("timestamp") - F.col("first_ts")) / DAY_MS))
    .withColumn("item_kind", F.substring("item_id", 1, 1))
)
early.persist(StorageLevel.DISK_ONLY)
say(f"Events in first {C.OBS_DAYS} days: {early.count():,}")


def n(action):
    return F.sum((F.col("action_type") == action).cast("int"))


feat = early.groupBy("user_id").agg(
    F.count("*").alias("n_actions"),
    F.countDistinct("day").alias("active_days"),
    ((F.max("timestamp") - F.min("timestamp")) / 3_600_000).alias("active_span_hours"),
    F.sum((F.col("day") <= 1).cast("int")).alias("actions_day0_1"),
    F.sum((F.col("day") >= 4).cast("int")).alias("actions_day4_7"),
    n("enter").alias("n_enter"), n("respond").alias("n_respond"), n("submit").alias("n_submit"),
    n("quit").alias("n_quit"), n("erase_choice").alias("n_erase_choice"),
    (n("play_audio") + n("pause_audio")).alias("n_audio"),
    (n("play_video") + n("pause_video")).alias("n_video"),
    F.countDistinct(F.when((F.col("item_kind") == "b") & (F.col("action_type") == "enter"), F.col("item_id"))).alias("n_bundles"),
    F.countDistinct(F.when(F.col("item_kind") == "l", F.col("item_id"))).alias("n_lectures"),
    F.countDistinct(F.when(F.col("item_kind") == "e", F.col("item_id"))).alias("n_explanations"),
    F.countDistinct("source").alias("n_sources"),
    F.avg(F.when(F.col("action_type") == "respond", F.col("cursor_time"))).alias("mean_cursor_time_ms"),
    # fairness / sensitive information (kept out of experiment A)
    F.avg((F.col("platform") == "mobile").cast("double")).alias("share_mobile"),
    n("pay").alias("n_pay"), n("refund").alias("n_refund"), n("enroll_coupon").alias("n_coupon"),
)

# Correctness: last answer per (student, question) vs the correct answer from EdNet-Contents
questions = (spark.read.csv(str(next(C.CONTENTS_DIR.rglob("questions.csv"))), header=True)
             .select(F.col("question_id").alias("item_id"), "correct_answer", "part"))
answers = (early.filter((F.col("action_type") == "respond") & (F.col("item_kind") == "q") & F.col("user_answer").isNotNull())
           .groupBy("user_id", "item_id").agg(F.max_by("user_answer", "timestamp").alias("final_answer"))
           .join(F.broadcast(questions), "item_id", "left"))
acc = answers.groupBy("user_id").agg(
    F.count("*").alias("n_questions_answered"),
    F.avg((F.col("final_answer") == F.col("correct_answer")).cast("double")).alias("accuracy"),
    F.countDistinct("part").alias("n_parts_practised"),
)

out = (feat.join(acc, "user_id", "left").join(eligible.select("user_id", "dropout"), "user_id")
       .fillna(0, subset=["n_questions_answered", "n_parts_practised"])
       .withColumn("trend_late_vs_early", F.col("actions_day4_7") / (F.col("actions_day0_1") + 1))
       .withColumn("platform_group", F.when(F.col("share_mobile") >= 0.5, "mobile").otherwise("web"))
       .withColumn("payer_group", F.when(F.col("n_pay") > 0, "payer").otherwise("free")))

pdf = out.toPandas()
pdf.to_csv(C.FEATURES_CSV, index=False)
say(f"Features: {len(pdf):,} students x {pdf.shape[1]} columns -> {C.FEATURES_CSV}")
print(pdf[["dropout", "platform_group", "payer_group"]].value_counts().to_string())
say("Done")
spark.stop()
