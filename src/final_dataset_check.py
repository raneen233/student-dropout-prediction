
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "training_dataset_day28.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 55)
print("FINAL DATASET CHECK")
print("=" * 55)

print("\nDataset shape:")
print(df.shape)

print("\nAll columns:")
for col in df.columns:
    print("-", col)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nTarget distribution:")
print(df["dropout"].value_counts())

print("\nTarget percentages:")
print(df["dropout"].value_counts(normalize=True) * 100)

print("\nSample records:")
print(df.head())

print("\nDataset check completed!")
