
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

TEST_START_YEAR = 2015

DATASETS = [
    {
        "entity": "driver",
        "file": "f1_driver_prediction_features.csv",
        "id_column": "driverId",
        "name_column": "driver_name",
        "metrics": [
            "podiums",
            "pole_starts",
            "wins",
            "average_finish",
            "average_grid",
        ],
    },
    {
        "entity": "constructor",
        "file": "f1_constructor_prediction_features.csv",
        "id_column": "constructorId",
        "name_column": "name",
        "metrics": [
            "points",
            "podiums",
            "pole_starts",
            "wins",
            "average_finish",
            "average_grid",
        ],
    },
]

LOWER_IS_BETTER = {"average_finish", "average_grid"}


# --------------------------------------------------
# LOAD SAVED MODEL PACKAGE
# --------------------------------------------------

def load_model_package(path):
    package = joblib.load(path)

    # The training scripts save dictionaries containing the estimator
    # and the feature names used during training.
    if isinstance(package, dict):
        model = package.get("model")
        features = package.get("features")

        if model is None or features is None:
            raise ValueError(
                f"Unexpected model package format: {path.name}"
            )

        return model, list(features)

    # Also support directly saved estimators.
    return package, list(
        getattr(package, "feature_names_in_", [])
    )


# --------------------------------------------------
# EVALUATION HELPERS
# --------------------------------------------------

def top_three_overlap(actual, predicted, metric):
    valid = pd.DataFrame({
        "actual": actual,
        "predicted": predicted,
    }).dropna()

    if valid.empty:
        return np.nan

    ascending = metric in LOWER_IS_BETTER

    actual_top = valid.sort_values(
        "actual", ascending=ascending
    ).head(3).index

    predicted_top = valid.sort_values(
        "predicted", ascending=ascending
    ).head(3).index

    return len(set(actual_top) & set(predicted_top))


def evaluate_predictions(actual, predicted, metric):
    valid = pd.DataFrame({
        "actual": actual,
        "predicted": predicted,
    }).dropna()

    if valid.empty:
        return None

    mae = mean_absolute_error(
        valid["actual"], valid["predicted"]
    )

    rmse = np.sqrt(mean_squared_error(
        valid["actual"], valid["predicted"]
    ))

    overlap = top_three_overlap(
        valid["actual"], valid["predicted"], metric
    )

    return {
        "mae": mae,
        "rmse": rmse,
        "top3_overlap": overlap,
        "test_rows": len(valid),
    }


# --------------------------------------------------
# BACKTEST EACH ENTITY AND METRIC
# --------------------------------------------------

def backtest_dataset(config):
    entity = config["entity"]
    path = DATA_DIR / config["file"]

    print(f"\n{'=' * 65}")
    print(f"BACKTESTING: {entity.upper()}")
    print(f"{'=' * 65}")

    df = pd.read_csv(path)
    all_results = []

    for metric in config["metrics"]:
        target_column = f"target_{metric}"
        lag_column = f"{metric}_lag1"

        if target_column not in df.columns:
            print(f"Skipping {metric}: target not found.")
            continue

        test = df[df["year"] >= TEST_START_YEAR].copy()
        test = test.dropna(subset=[target_column])

        if test.empty:
            print(f"Skipping {metric}: no test rows.")
            continue

        # Previous-season baseline.
        if lag_column in test.columns:
            baseline_result = evaluate_predictions(
                test[target_column],
                test[lag_column],
                metric,
            )

            if baseline_result:
                all_results.append({
                    "entity": entity,
                    "metric": metric,
                    "model": "previous_season_baseline",
                    "test_start_year": int(test["year"].min()),
                    "test_end_year": int(test["year"].max()),
                    **baseline_result,
                })

        for model_type in ["ridge", "random_forest"]:
            model_path = (
                MODEL_DIR
                / f"{entity}_{metric}_{model_type}.joblib"
            )

            if not model_path.exists():
                print(f"Missing model: {model_path.name}")
                continue

            model, features = load_model_package(model_path)

            # Historical feature rows must contain all training features.
            missing = [c for c in features if c not in test.columns]

            if missing:
                print(
                    f"Skipping {model_type} for {metric}; "
                    f"missing features: {missing}"
                )
                continue

            X = test[features].copy()

            if X.isna().any().any():
                X = X.fillna(
                    X.median(numeric_only=True)
                ).fillna(0)

            predictions = model.predict(X)

            result = evaluate_predictions(
                test[target_column],
                predictions,
                metric,
            )

            if result:
                all_results.append({
                    "entity": entity,
                    "metric": metric,
                    "model": model_type,
                    "test_start_year": int(test["year"].min()),
                    "test_end_year": int(test["year"].max()),
                    **result,
                })

    return all_results


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":
    results = []

    for config in DATASETS:
        results.extend(backtest_dataset(config))

    if not results:
        raise RuntimeError(
            "No backtest results were generated. Check the feature "
            "files, target columns, and saved model files."
        )

    report = pd.DataFrame(results)

    report = report.sort_values(
        ["entity", "metric", "mae"]
    )

    output_path = REPORT_DIR / "season_prediction_backtest.csv"
    report.to_csv(output_path, index=False)

    print(f"\n{'=' * 65}")
    print("HISTORICAL BACKTEST RESULTS")
    print(f"{'=' * 65}")

    print(
        report[
            [
                "entity",
                "metric",
                "model",
                "mae",
                "rmse",
                "top3_overlap",
                "test_rows",
            ]
        ].to_string(index=False)
    )

    print(f"\nReport saved to: {output_path}")
    print("\nLower MAE and RMSE are better.")
    print("Higher top-three overlap is better.")
