
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"

# Load registration and student information
registration = pd.read_csv(
    DATA_DIR / "studentRegistration.csv",
    na_values=["?"]
)

students = pd.read_csv(
    DATA_DIR / "studentInfo.csv"
)

# Merge datasets
df = registration.merge(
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

# Keep withdrawn students only
withdrawn = df[df["final_result"] == "Withdrawn"].copy()

# Remove records without an unregistration date
withdrawn = withdrawn.dropna(
    subset=["date_unregistration"]
)

print("=" * 55)
print("DROPOUT TIMING ANALYSIS")
print("=" * 55)

print("\nTotal withdrawn students with dates:")
print(len(withdrawn))

print("\nUnregistration date statistics:")
print(
    withdrawn["date_unregistration"].describe()
)

# Count withdrawal timing
before_day_28 = (
    withdrawn["date_unregistration"] <= 28
).sum()

after_day_28 = (
    withdrawn["date_unregistration"] > 28
).sum()

print("\nWithdrawal timing relative to Day 28:")
print("By Day 28:", before_day_28)
print("After Day 28:", after_day_28)

print(
    "Percentage by Day 28:",
    round(before_day_28 / len(withdrawn) * 100, 2),
    "%"
)

# Check negative dates separately
print("\nWithdrawals before course start:")
print(
    (withdrawn["date_unregistration"] < 0).sum()
)

print("\nTiming analysis completed!")
