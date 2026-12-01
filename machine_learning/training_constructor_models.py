
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. Paths and settings
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT / "data" / "processed"
    / "f1_constructor_prediction_features.csv"
)
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END_YEAR = 2014
TEST_START_YEAR = 2015

TARGETS = {
    "points": "target_points",
    "podiums": "target_podiums",
    "pole_starts": "target_pole_starts",
    "wins": "target_wins",
    "average_finish": "target_average_finish",
    "average_grid": "target_average_grid",
}

LOWER_IS_BETTER = {"average_finish", "average_grid"}

IDENTIFIER_COLUMNS = {
    "year",
    "constructorId",
    "name",
}


# --------------------------------------------------
# 2. Evaluation helper
# --------------------------------------------------

def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[valid]
    predicted = predicted[valid]

    if len(actual) == 0:
        return np.nan, np.nan

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    return mae, rmse


def calculate_top3_overlap(
    evaluation_df,
    metric,
    prediction_column,
):
    """Average top-three overlap across test seasons."""

    ascending = metric in LOWER_IS_BETTER
    overlaps = []

    for _, season_df in evaluation_df.groupby("year"):
        season_df = season_df.dropna(
            subset=["actual", prediction_column]
        )

        if season_df.empty:
            continue

        actual_top3 = set(
            season_df.sort_values(
                "actual",
                ascending=ascending,
            ).head(3)["constructorId"]
        )

        predicted_top3 = set(
            season_df.sort_values(
                prediction_column,
                ascending=ascending,
            ).head(3)["constructorId"]
        )

        overlaps.append(len(actual_top3 & predicted_top3))

    return float(np.mean(overlaps)) if overlaps else np.nan


# --------------------------------------------------
# 3. Load features
# --------------------------------------------------

print("Loading constructor prediction features...")

df = pd.read_csv(DATA_PATH, low_memory=False)
df = df.sort_values(["year", "constructorId"]).reset_index(drop=True)

feature_columns = [
    column
    for column in df.columns
    if column not in IDENTIFIER_COLUMNS
    and not column.startswith("target_")
]

feature_columns = [
    column for column in feature_columns
    if df[column].notna().any()
]

print(f"Rows available: {len(df):,}")
print(f"Historical feature columns: {len(feature_columns)}")
print(f"Training through: {TRAIN_END_YEAR}")
print(f"Testing from: {TEST_START_YEAR}")


# --------------------------------------------------
# 4. Train, evaluate and compare
# --------------------------------------------------

all_results = []

for metric, target_column in TARGETS.items():
    print("\n" + "=" * 60)
    print(f"Training models for: {metric}")
    print("=" * 60)

    target_df = df.dropna(subset=[target_column]).copy()

    train = target_df[target_df["year"] <= TRAIN_END_YEAR]
    test = target_df[target_df["year"] >= TEST_START_YEAR]

    if train.empty or test.empty:
        print("Insufficient training or testing data. Skipping.")
        continue

    X_train = train[feature_columns]
    y_train = train[target_column]

    X_test = test[feature_columns]
    y_test = test[target_column]

    models = {
        "ridge": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0)),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1,
            )),
        ]),
    }

    evaluation = test[
        ["year", "constructorId", "name"]
    ].copy()

    evaluation["actual"] = y_test.to_numpy()

    # Baseline: predict the previous season's result.
    baseline_column = f"{metric}_lag1"
    baseline_predictions = test[baseline_column].to_numpy()

    evaluation["previous_season_baseline"] = baseline_predictions

    baseline_mae, baseline_rmse = calculate_metrics(
        y_test,
        baseline_predictions,
    )

    baseline_overlap = calculate_top3_overlap(
        evaluation,
        metric,
        "previous_season_baseline",
    )

    all_results.append({
        "metric": metric,
        "model": "previous_season_baseline",
        "train_rows": len(train),
        "test_rows": len(test),
        "test_start_year": int(test["year"].min()),
        "test_end_year": int(test["year"].max()),
        "mae": baseline_mae,
        "rmse": baseline_rmse,
        "average_top3_overlap": baseline_overlap,
    })

    print(
        f"previous_season_baseline: "
        f"MAE={baseline_mae:.3f}, "
        f"RMSE={baseline_rmse:.3f}, "
        f"Top-3 overlap={baseline_overlap:.2f}/3"
    )

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        mae, rmse = calculate_metrics(y_test, predictions)

        prediction_column = f"{model_name}_prediction"
        evaluation[prediction_column] = predictions

        overlap = calculate_top3_overlap(
            evaluation,
            metric,
            prediction_column,
        )

        all_results.append({
            "metric": metric,
            "model": model_name,
            "train_rows": len(train),
            "test_rows": len(test),
            "test_start_year": int(test["year"].min()),
            "test_end_year": int(test["year"].max()),
            "mae": mae,
            "rmse": rmse,
            "average_top3_overlap": overlap,
        })

        model_path = (
            MODEL_DIR / f"constructor_{metric}_{model_name}.joblib"
        )

        joblib.dump({
            "model": model,
            "features": feature_columns,
            "target": target_column,
            "metric": metric,
            "lower_is_better": metric in LOWER_IS_BETTER,
        }, model_path)

        print(
            f"{model_name}: "
            f"MAE={mae:.3f}, "
            f"RMSE={rmse:.3f}, "
            f"Top-3 overlap={overlap:.2f}/3"
        )
        print(f"Saved: {model_path}")


# --------------------------------------------------
# 5. Save comparison report
# --------------------------------------------------

report = pd.DataFrame(all_results)

report_path = REPORT_DIR / "constructor_model_comparison.csv"
report.to_csv(report_path, index=False)

print("\n" + "=" * 60)
print("CONSTRUCTOR MODEL COMPARISON COMPLETE")
print("=" * 60)

if not report.empty:
    print(
        report.sort_values(["metric", "mae"]).to_string(index=False)
    )

print(f"\nReport saved to: {report_path}")
print("Lower MAE and RMSE are better.")
print("Higher top-three overlap is better.")

