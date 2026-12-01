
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


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT_DIR
    / "data"
    / "processed"
    / "f1_reliability_features.csv"
)
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 60)
print("FORMULA 1 - RELIABILITY PREDICTION")
print("=" * 60)

df = pd.read_csv(DATA_PATH, low_memory=False)

target = "target_dnf"

numeric_features = [
    "year",
    "grid",
    "circuitId",
    "driver_age",
    "driver_previous_starts",
    "constructor_previous_entries",
    "driver_prior_dnf_rate",
    "constructor_prior_dnf_rate",
]

categorical_features = [
    "driverId",
    "constructorId",
]

numeric_features = [
    col for col in numeric_features if col in df.columns
]
categorical_features = [
    col for col in categorical_features if col in df.columns
]

feature_columns = numeric_features + categorical_features

df = df.dropna(subset=[target, "year"]).copy()
df[target] = df[target].astype(int)

# Chronological split
train = df[df["year"] <= 2018].copy()
test = df[df["year"] >= 2019].copy()

if train.empty or test.empty:
    raise ValueError("Training or test set is empty.")

X_train = train[feature_columns]
y_train = train[target]

X_test = test[feature_columns]
y_test = test[target]

print(f"Total records: {len(df):,}")
print(f"Training records: {len(train):,}")
print(f"Testing records: {len(test):,}")
print(f"Training seasons: {train['year'].min()}–{train['year'].max()}")
print(f"Testing seasons: {test['year'].min()}–{test['year'].max()}")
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
# BASELINE AND MODELS
# --------------------------------------------------

# Predicting the most common class is a useful baseline.
baseline_prediction = int(y_train.mean() >= 0.5)
baseline_predictions = [baseline_prediction] * len(y_test)

print("\nBaseline majority-class accuracy:")
print(f"{accuracy_score(y_test, baseline_predictions):.4f}")

models = {
    "logistic_regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    ),
}


# --------------------------------------------------
# TRAIN AND EVALUATE
# --------------------------------------------------

comparison = []

for model_name, classifier in models.items():
    print("\n" + "=" * 60)
    print(f"MODEL: {model_name}")
    print("=" * 60)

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

    auc = (
        roc_auc_score(y_test, probabilities)
        if y_test.nunique() == 2
        else float("nan")
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {auc:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Classified finish", "Did not finish"],
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    model_path = MODEL_DIR / f"{model_name}_reliability_model.joblib"
    joblib.dump(pipeline, model_path)
    print(f"Saved model: {model_path}")

    comparison.append(
        {
            "model": model_name,
            "accuracy": accuracy,
            "roc_auc": auc,
        }
    )


# --------------------------------------------------
# SAVE COMPARISON
# --------------------------------------------------

comparison_df = pd.DataFrame(comparison).sort_values(
    "roc_auc",
    ascending=False,
)

report_path = REPORT_DIR / "reliability_model_comparison.csv"
comparison_df.to_csv(report_path, index=False)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
print(comparison_df.to_string(index=False))
print(f"\nSaved report: {report_path}")
print("\nReliability model training complete.")
