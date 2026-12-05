
import pandas as pd
from pathlib import Path

# Project data directory
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Load datasets
files = {
    "studentInfo": "studentInfo.csv",
    "studentAssessment": "studentAssessment.csv",
    "studentRegistration": "studentRegistration.csv",
    "assessments": "assessments.csv",
    "courses": "courses.csv",
    "vle": "vle.csv",
}

datasets = {}

for name, filename in files.items():
    path = DATA_DIR / filename
    datasets[name] = pd.read_csv(path)

print("=" * 60)
print("OULAD DATASET INSPECTION")
print("=" * 60)

for name, df in datasets.items():
    print(f"\nDataset: {name}")
    print("-" * 40)
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nMissing values:")
    print(df.isnull().sum())

print("\nInspection completed successfully!")
