
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "studentVle.csv"

chunksize = 300_000
weekly_clicks = []

print("=" * 55)
print("WEEKLY STUDENT ACTIVITY ANALYSIS")
print("=" * 55)

for chunk in pd.read_csv(DATA_PATH, chunksize=chunksize):

    # Keep activity within the first 28 days
    early_activity = chunk[
        (chunk["date"] >= 0) &
        (chunk["date"] <= 28)
    ].copy()

    # Aggregate clicks for each student and course
    grouped = (
        early_activity.groupby(
            ["code_module", "code_presentation", "id_student"]
        )["sum_click"]
        .sum()
        .reset_index()
    )

    weekly_clicks.append(grouped)

    print("Processed a chunk...")

# Combine all partial results
result = pd.concat(weekly_clicks, ignore_index=True)

result = (
    result.groupby(
        ["code_module", "code_presentation", "id_student"]
    )["sum_click"]
    .sum()
    .reset_index()
)

print("\nFirst 28 days activity results")
print("-" * 55)

print("Student-course records:", len(result))
print("Total clicks:", int(result["sum_click"].sum()))

print("\nActivity statistics:")
print(result["sum_click"].describe())

print("\nStudents with zero recorded clicks:")
print((result["sum_click"] == 0).sum())

# Save early activity
output_dir = BASE_DIR / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "student_early_activity.csv"
result.to_csv(output_path, index=False)

print("\nEarly activity saved successfully!")
print(output_path)
