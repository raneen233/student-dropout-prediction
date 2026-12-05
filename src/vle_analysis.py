
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "studentVle.csv"

# Read the large file in smaller parts
chunksize = 300_000

total_rows = 0
unique_students = set()
aggregated_chunks = []

print("=" * 50)
print("STUDENT VLE DATA ANALYSIS")
print("=" * 50)

for chunk in pd.read_csv(DATA_PATH, chunksize=chunksize):

    total_rows += len(chunk)

    unique_students.update(chunk["id_student"].unique())

    # Calculate total clicks for each student in each course
    grouped = (
        chunk.groupby(
            ["code_module", "code_presentation", "id_student"]
        )["sum_click"]
        .sum()
        .reset_index()
    )

    aggregated_chunks.append(grouped)

    print(f"Processed {total_rows:,} rows...")

# Combine results from all chunks
summary = pd.concat(aggregated_chunks, ignore_index=True)

summary = (
    summary.groupby(
        ["code_module", "code_presentation", "id_student"]
    )["sum_click"]
    .sum()
    .reset_index()
)

print("\nAnalysis Results")
print("-" * 50)

print("Total interaction records:", f"{total_rows:,}")
print("Unique students:", f"{len(unique_students):,}")
print("Student-course records:", f"{len(summary):,}")

print("\nTop 10 students by total clicks:")
print(summary.sort_values("sum_click", ascending=False).head(10))

# Save the summarized data
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_path = OUTPUT_DIR / "student_vle_summary.csv"
summary.to_csv(output_path, index=False)

print("\nSummary saved successfully!")
print(output_path)
