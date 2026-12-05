
import pandas as pd
from pathlib import Path
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

MODELS_DIR.mkdir(exist_ok=True)

# 1. Load dataset
df = pd.read_csv(
    DATA_DIR / "processed" / "training_dataset_day28.csv",
    na_values=["?"]
)

print("=" * 55)
print("PREPARING DATA - GROUP SPLIT")
print("=" * 55)

# 2. Define features and target
target = "dropout"

fairness_columns = ["gender", "disability", "region"]

categorical_features = [
    "code_module",
    "code_presentation",
    "highest_education",
    "imd_band",
    "age_band"
]

numerical_features = [
    "num_of_prev_attempts",
    "studied_credits",
    "date_registration",
    "sum_click"
]

feature_columns = categorical_features + numerical_features

X = df[feature_columns].copy()
y = df[target].copy()

fairness_data = df[fairness_columns].copy()

# Use student ID only for grouping, not as a model feature
groups = df["id_student"]

# 3. Split by student ID
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

fairness_train = fairness_data.iloc[train_idx]
fairness_test = fairness_data.iloc[test_idx]

# 4. Preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

preprocessor = ColumnTransformer(transformers=[
    ("cat", categorical_transformer, categorical_features),
    ("num", numerical_transformer, numerical_features)
])

# 5. Fit on training data only
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# 6. Check student overlap
train_students = set(groups.iloc[train_idx])
test_students = set(groups.iloc[test_idx])

overlap = train_students.intersection(test_students)

print("\nStudent grouping check:")
print("Unique training students:", len(train_students))
print("Unique testing students:", len(test_students))
print("Students appearing in both:", len(overlap))

# 7. Save files
joblib.dump(preprocessor, MODELS_DIR / "preprocessor.pkl")

joblib.dump(
    {
        "X_train": X_train_processed,
        "X_test": X_test_processed,
        "y_train": y_train,
        "y_test": y_test,
        "fairness_train": fairness_train,
        "fairness_test": fairness_test
    },
    MODELS_DIR / "prepared_data.pkl"
)

print("\nTraining records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])

print("\nProcessed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nSaved successfully!")
print("Data preparation completed!")
