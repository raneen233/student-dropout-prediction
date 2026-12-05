
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load datasets
students = pd.read_csv(
    DATA_DIR / "raw" / "studentInfo.csv"
)

registration = pd.read_csv(
    DATA_DIR / "raw" / "studentRegistration.csv",
    na_values=["?"]
)

early_activity = pd.read_csv(
    DATA_DIR / "processed" / "student_early_activity.csv"
)

keys = [
    "id_student",
    "code_module",
    "code_presentation"
]

print("=" * 60)
print("FINAL DAY 28 TRAINING DATASET")
print("=" * 60)

# Merge student and registration data
df = students.merge(
    registration,
    on=keys,
    how="left",
    validate="one_to_one"
)

# Merge early activity
df = df.merge(
    early_activity,
    on=keys,
    how="left",
    validate="one_to_one"
)

# No recorded activity means zero recorded clicks
df["sum_click"] = df["sum_click"].fillna(0)

# Define conditions
valid_registration = (
    df["date_registration"].notna()
    & (df["date_registration"] <= 28)
)

not_unregistered_by_day28 = (
    df["date_unregistration"].isna()
    | (df["date_unregistration"] > 28)
)

withdrawn_with_unknown_date = (
    (df["final_result"] == "Withdrawn")
    & df["date_unregistration"].isna()
)

# Keep students whose status at Day 28 is known
eligible = df[
    valid_registration
    & not_unregistered_by_day28
    & ~withdrawn_with_unknown_date
].copy()

# Target: 1 = Withdrawn after Day 28, 0 = Other result
eligible["dropout"] = (
    eligible["final_result"] == "Withdrawn"
).astype(int)

print("\nInitial records:", len(df))
print("Missing registration dates:",
      df["date_registration"].isna().sum())

print("Registered after Day 28:",
      (df["date_registration"] > 28).sum())

print("Unregistered by Day 28:",
      (
          df["date_unregistration"].notna()
          & (df["date_unregistration"] <= 28)
      ).sum())

print("Withdrawn with unknown unregistration date:",
      withdrawn_with_unknown_date.sum())

print("\nFinal eligible records:", len(eligible))

print("\nTarget distribution:")
print(eligible["dropout"].value_counts())

print("\nTarget percentages:")
print(
    (eligible["dropout"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nEarly activity statistics:")
print(eligible["sum_click"].describe())

print("\nStudents with zero recorded clicks:",
      (eligible["sum_click"] == 0).sum())

# Save final dataset
output_dir = DATA_DIR / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "training_dataset_day28.csv"

eligible.to_csv(output_path, index=False)

print("\nFinal training dataset saved!")
print(output_path)
