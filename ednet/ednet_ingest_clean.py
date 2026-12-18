"""
STEPS 1 + 3 - Ingest and clean EdNet KT4 with PySpark.

Stage A: 297,915 per-student CSV files -> one Parquet dataset partitioned by year_month
Stage B: data-quality checks + cleaning -> clean Parquet dataset partitioned by year_month
Writes ednet_output/results/data_quality_report.csv (counts before/after each step).

Run:  python ednet/ednet_ingest_clean.py
"""
import csv
import time

from pyspark.sql import SparkSession, functions as F, types as T

import config as C

t0 = time.time()
spark = (
    SparkSession.builder.appName("EdNet-KT4-ingest-clean")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "400")
    .config("spark.sql.files.openCostInBytes", "8192")     # pack many tiny files into each task
    .config("spark.sql.files.maxPartitionBytes", "128m")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")
report = []


def log(step, rows, note=""):
    report.append({"step": step, "rows": rows, "note": note})
    print(f"[{time.time() - t0:7.1f}s] {step:45s} {rows:>14,}  {note}")


# ------------------------------------------------------------------ Stage A: CSV -> Parquet
schema = T.StructType([
    T.StructField("timestamp", T.LongType()),
    T.StructField("action_type", T.StringType()),
    T.StructField("item_id", T.StringType()),
    T.StructField("cursor_time", T.DoubleType()),
    T.StructField("source", T.StringType()),
    T.StructField("user_answer", T.StringType()),
    T.StructField("platform", T.StringType()),
])

raw = (
    spark.read.option("pathGlobFilter", "*.csv").csv("file://" + str(C.KT4_DIR), header=True, schema=schema)
    .withColumn("user_id", F.regexp_extract(F.col("_metadata.file_path"), r"u(\d+)\.csv$", 1).cast("long"))
    .withColumn("event_time", F.to_timestamp(F.from_unixtime(F.col("timestamp") / 1000)))
    .withColumn("year_month", F.date_format("event_time", "yyyy-MM"))
)
print("Input partitions (Spark tasks):", raw.rdd.getNumPartitions())

raw.write.mode("overwrite").partitionBy("year_month").parquet(str(C.PARQUET_RAW))
df = spark.read.parquet(str(C.PARQUET_RAW))
n_raw = df.count()
log("A. Raw rows loaded (all CSVs)", n_raw)
log("   Students (files)", df.select("user_id").distinct().count())
print(f"Stage A done: CSV -> Parquet partitioned by year_month in {time.time() - t0:.1f}s")

# ------------------------------------------------------------------ Stage B: quality checks
log("B. Missing timestamp", df.filter(F.col("timestamp").isNull()).count())
log("   Missing action_type", df.filter(F.col("action_type").isNull()).count())
log("   Missing item_id", df.filter(F.col("item_id").isNull()).count())
log("   Missing platform", df.filter(F.col("platform").isNull()).count())
log("   Missing source", df.filter(F.col("source").isNull()).count())
log("   Unknown action_type", df.filter(~F.col("action_type").isin(C.VALID_ACTIONS)).count())
log("   Timestamp outside 2015-2021",
    df.filter((F.col("event_time") < "2015-01-01") | (F.col("event_time") >= "2022-01-01")).count())
log("   Negative cursor_time", df.filter(F.col("cursor_time") < 0).count())
log("   cursor_time > 1 hour (outlier)", df.filter(F.col("cursor_time") > 3_600_000).count())

# ------------------------------------------------------------------ Stage B: cleaning
clean = (
    df.filter(F.col("timestamp").isNotNull() & F.col("action_type").isNotNull() & F.col("user_id").isNotNull())
    .filter(F.col("action_type").isin(C.VALID_ACTIONS))
    .filter((F.col("event_time") >= "2015-01-01") & (F.col("event_time") < "2022-01-01"))
    .withColumn("cursor_time", F.when((F.col("cursor_time") < 0) | (F.col("cursor_time") > 3_600_000), None)
                .otherwise(F.col("cursor_time")))
    .withColumn("platform", F.coalesce(F.lower(F.col("platform")), F.lit("unknown")))
    .withColumn("source", F.coalesce(F.col("source"), F.lit("unknown")))
    .withColumn("user_answer", F.when(F.trim(F.col("user_answer")) == "", None).otherwise(F.col("user_answer")))
    .dropDuplicates(["user_id", "timestamp", "action_type", "item_id", "user_answer", "source"])
)
clean.write.mode("overwrite").partitionBy("year_month").parquet(str(C.PARQUET_CLEAN))
clean = spark.read.parquet(str(C.PARQUET_CLEAN))
n_clean = clean.count()
log("C. Rows after cleaning", n_clean, f"removed {n_raw - n_clean:,} ({(n_raw - n_clean) / n_raw:.2%})")
log("   Students after cleaning", clean.select("user_id").distinct().count())
log("   year_month partitions", clean.select("year_month").distinct().count())

with open(C.RESULTS_DIR / "data_quality_report.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["step", "rows", "note"])
    w.writeheader(); w.writerows(report)

print(f"\nDone in {time.time() - t0:.1f}s. Clean Parquet: {C.PARQUET_CLEAN}")
spark.stop()
