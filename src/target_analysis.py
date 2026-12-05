
import pandas as pd
from pathlib import Path

# Load student information
DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data" / "raw" / "studentInfo.csv"
)

df = pd.read_csv(DATA_PATH)

# Display original target distribution
print("=" * 50)
print("STUDENT FINAL RESULT DISTRIBUTION")
print("=" * 50)

counts = df["final_result"].value_counts()

print("\nNumber of students:")
print(counts)

print("\nPercentage of students:")
print((df["final_result"].value_counts(normalize=True) * 100).round(2))

# Create binary target
df["dropout"] = (df["final_result"] == "Withdrawn").astype(int)

print("\n" + "=" * 50)
print("BINARY DROPOUT TARGET")
print("=" * 50)

print(df["dropout"].value_counts())

print("\nDropout percentage:")
print(round(df["dropout"].mean() * 100, 2), "%")

print("\nTarget analysis completed!")
