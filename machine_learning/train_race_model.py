
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "processed" / "f1_ml_features.csv"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 60)
print("FORMULA 1 - PODIUM PREDICTION MODEL")
print("=" * 60)

df = pd.read_csv(DATA_PATH, low_memory = False)

print(f"Loaded records: {len(df):,}")
print(f"Season range: {df['year'].min()}–{df['year'].max()}")


# --------------------------------------------------
# TARGET AND FEATURES
# --------------------------------------------------

target = "target_podium"

# Only information available by the end of qualifying.
# Exclude current race results and other post-race information.
numeric_features = [
    "grid",
    "circuitId",
    "driver_age",
    "previous_points",
    "previous_wins",
    "previous_podiums",
    "points_last_3",
    "wins_last_3",
]

categorical_features = [
    "driverId",
    "constructorId",
]

# Retain only columns that exist in the feature dataset.
numeric_features = [
    col for col in numeric_features if col in df.columns
]
categorical_features = [
    col for col in categorical_features if col in df.columns
]

feature_columns = numeric_features + categorical_features

df = df.dropna(subset=[target, "year"]).copy()
df[target] = df[target].astype(int)

# Chronological split: train on older seasons, test on later seasons.
# This better reflects how the model would perform on future races.
train_mask = df["year"] <= 2018
test_mask = df["year"] >= 2019

X_train = df.loc[train_mask, feature_columns]
y_train = df.loc[train_mask, target]

X_test = df.loc[test_mask, feature_columns]
y_test = df.loc[test_mask, target]

if X_train.empty or X_test.empty:
    raise ValueError(
        "Training or test data is empty. Check the season range."
    )

print(f"Training records: {len(X_train):,} (seasons through 2018)")
print(f"Testing records:  {len(X_test):,} (seasons 2019 onward)")
print(f"Features: {feature_columns}")


# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
            ),
        ),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ]
)


# --------------------------------------------------
# MODELS
# --------------------------------------------------

models = {
    "logistic_regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    ),
}


# --------------------------------------------------
# TRAIN AND EVALUATE
# --------------------------------------------------

results = []

for model_name, classifier in models.items():
    print("\n" + "-" * 60)
    print(f"Training: {model_name}")
    print("-" * 60)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)

    # ROC-AUC needs both classes in the test set.
    auc = (
        roc_auc_score(y_test, probabilities)
        if y_test.nunique() == 2
        else float("nan")
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC:  {auc:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["No podium", "Podium"],
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    results.append(
        {
            "model": model_name,
            "accuracy": accuracy,
            "roc_auc": auc,
        }
    )

    model_path = MODEL_DIR / f"{model_name}_podium_model.joblib"
    joblib.dump(pipeline, model_path)
    print(f"Saved model: {model_path}")


# --------------------------------------------------
# SAVE COMPARISON REPORT
# --------------------------------------------------

results_df = pd.DataFrame(results).sort_values(
    by="roc_auc",
    ascending=False,
)

report_path = REPORT_DIR / "podium_model_comparison.csv"
results_df.to_csv(report_path, index=False)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
print(results_df.to_string(index=False))
print(f"\nSaved comparison report: {report_path}")
print("\nTraining complete.")
