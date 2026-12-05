
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "student_merged.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("FEATURE ANALYSIS")
print("=" * 60)

print("\n1. Dataset information:")
print(df.info())

print("\n2. Numerical features:")
print(df.describe())

categorical_columns = [
    "code_module",
    "code_presentation",
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "disability",
    "final_result"
]

print("\n3. Categorical feature values:")

for column in categorical_columns:
    print(f"\n{column}:")
    print(df[column].value_counts(dropna=False))

print("\n4. Average clicks by final result:")
print(
    df.groupby("final_result")["sum_click"]
    .mean()
    .round(2)
)

print("\n5. Average clicks by dropout status:")
print(
    df.groupby("dropout")["sum_click"]
    .mean()
    .round(2)
)

print("\nFeature analysis completed!")
