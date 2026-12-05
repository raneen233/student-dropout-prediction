
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"

# Read registration data
registration = pd.read_csv(
    DATA_DIR / "studentRegistration.csv",
    na_values=["?"]
)

# Read student information
students = pd.read_csv(
    DATA_DIR / "studentInfo.csv"
)

print("=" * 60)
print("STUDENT REGISTRATION ANALYSIS")
print("=" * 60)

print("\n1. Dataset shape:")
print(registration.shape)

print("\n2. Missing values:")
print(registration.isnull().sum())

print("\n3. Registration date statistics:")
print(registration["date_registration"].describe())

print("\n4. Unregistration date statistics:")
print(registration["date_unregistration"].describe())

print("\n5. Students with unregistration dates:")
print(registration["date_unregistration"].notna().sum())

print("\n6. Students without unregistration dates:")
print(registration["date_unregistration"].isna().sum())

# Merge registration with final result
merged = registration.merge(
    students[
        [
            "id_student",
            "code_module",
            "code_presentation",
            "final_result"
        ]
    ],
    on=["id_student", "code_module", "code_presentation"],
    how="left"
)

print("\n7. Average unregistration date by final result:")
print(
    merged.groupby("final_result")["date_unregistration"]
    .mean()
    .round(2)
)

print("\n8. Unregistration records by final result:")
print(
    merged.groupby("final_result")["date_unregistration"]
    .count()
)

print("\nRegistration analysis completed!")
