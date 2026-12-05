
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"

registration = pd.read_csv(
    DATA_DIR / "studentRegistration.csv",
    na_values=["?"]
)

students = pd.read_csv(
    DATA_DIR / "studentInfo.csv"
)

keys = [
    "id_student",
    "code_module",
    "code_presentation"
]

df = students.merge(
    registration,
    on=keys,
    how="left"
)

withdrawn = df["final_result"] == "Withdrawn"

print("=" * 55)
print("DAY 28 ELIGIBILITY CHECK")
print("=" * 55)

print("\nTotal records:", len(df))

print("\nMissing registration dates:")
print(df["date_registration"].isna().sum())

print("\nRegistered after Day 28:")
print((df["date_registration"] > 28).sum())

print("\nRegistered by Day 28:")
print(
    (
        df["date_registration"].notna()
        & (df["date_registration"] <= 28)
    ).sum()
)

print("\nUnregistered by Day 28:")
print(
    (
        df["date_unregistration"].notna()
        & (df["date_unregistration"] <= 28)
    ).sum()
)

print("\nWithdrawn with missing unregistration date:")
print(
    (
        withdrawn
        & df["date_unregistration"].isna()
    ).sum()
)

print("\nEligibility check completed!")
