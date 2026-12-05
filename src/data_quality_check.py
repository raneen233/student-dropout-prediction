
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

students = pd.read_csv(DATA_DIR / "raw" / "studentInfo.csv", na_values=["?"])
registration = pd.read_csv(
    DATA_DIR / "raw" / "studentRegistration.csv",
    na_values=["?"]
)

df = students.merge(
    registration,
    on=["id_student", "code_module", "code_presentation"],
    how="left",
    validate="one_to_one"
)

print("=" * 55)
print("1. UNKNOWN VALUES IN FINAL DATASET")
print("=" * 55)

final_df = pd.read_csv(
    DATA_DIR / "processed" / "training_dataset_day28.csv"
)

for col in final_df.select_dtypes(include="object").columns:
    count = (final_df[col] == "?").sum()
    if count > 0:
        print(f"{col}: {count} question marks")

print("\nMissing values in imd_band:")
print(final_df["imd_band"].isna().sum())

print("\n" + "=" * 55)
print("2. EXCLUSION CONDITIONS")
print("=" * 55)

missing_registration = df["date_registration"].isna()
late_registration = df["date_registration"] > 28
unregistered_by_day28 = (
    df["date_unregistration"].notna()
    & (df["date_unregistration"] <= 28)
)
withdrawn_unknown_date = (
    (df["final_result"] == "Withdrawn")
    & df["date_unregistration"].isna()
)

print("Missing registration:", missing_registration.sum())
print("Registered after Day 28:", late_registration.sum())
print("Unregistered by Day 28:", unregistered_by_day28.sum())
print("Withdrawn with unknown date:", withdrawn_unknown_date.sum())

eligible = (
    ~missing_registration
    & ~late_registration
    & ~unregistered_by_day28
    & ~withdrawn_unknown_date
)

print("\nFinal eligible count:", eligible.sum())

print("\n" + "=" * 55)
print("3. WITHDRAWN STUDENTS")
print("=" * 55)

print(
    "All withdrawn students:",
    (df["final_result"] == "Withdrawn").sum()
)

print(
    "Eligible withdrawn students:",
    (
        eligible
        & (df["final_result"] == "Withdrawn")
    ).sum()
)

print("\nData quality check completed!")
