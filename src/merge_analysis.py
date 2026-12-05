
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load student information
student_info = pd.read_csv(
    DATA_DIR / "raw" / "studentInfo.csv"
)

# Load VLE summary
vle_summary = pd.read_csv(
    DATA_DIR / "processed" / "student_vle_summary.csv"
)

keys = [
    "id_student",
    "code_module",
    "code_presentation"
]

print("=" * 50)
print("MERGING STUDENT AND VLE DATA")
print("=" * 50)

# Check whether the merge keys are unique
print("\nStudent info duplicate keys:")
print(student_info.duplicated(subset=keys).sum())

print("\nVLE summary duplicate keys:")
print(vle_summary.duplicated(subset=keys).sum())

# Keep all students, including those without VLE records
merged = student_info.merge(
    vle_summary,
    on=keys,
    how="left"
)

# Students without recorded VLE activity get zero clicks
merged["sum_click"] = merged["sum_click"].fillna(0)

# Create binary dropout target
merged["dropout"] = (
    merged["final_result"] == "Withdrawn"
).astype(int)

print("\nMerged dataset information")
print("-" * 50)

print("Rows:", merged.shape[0])
print("Columns:", merged.shape[1])

print("\nDropout distribution:")
print(merged["dropout"].value_counts())

print("\nStudents with zero recorded clicks:")
print((merged["sum_click"] == 0).sum())

print("\nMissing values:")
print(merged.isnull().sum())

# Save merged dataset
output_dir = DATA_DIR / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "student_merged.csv"
merged.to_csv(output_path, index=False)

print("\nMerged dataset saved successfully!")
print(output_path)
