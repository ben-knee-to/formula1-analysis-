
from pathlib import Path

import joblib
import pandas as pd


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DRIVER_FEATURES_FILE = DATA_DIR / "f1_driver_prediction_features.csv"
CONSTRUCTOR_FEATURES_FILE = (
    DATA_DIR / "f1_constructor_prediction_features.csv"
)

DRIVER_ID = "driverId"
DRIVER_NAME = "driver_name"

CONSTRUCTOR_ID = "constructorId"
CONSTRUCTOR_NAME = "name"

METRICS = [
    "podiums",
    "pole_starts",
    "wins",
    "average_finish",
    "average_grid",
]

CONSTRUCTOR_METRICS = [
    "points",
    "podiums",
    "pole_starts",
    "wins",
    "average_finish",
    "average_grid",
]

LOWER_IS_BETTER = {"average_finish", "average_grid"}


# --------------------------------------------------
# LOAD FEATURES
# --------------------------------------------------

def load_latest_season_features(file_path):
    print(f"\nLoading: {file_path.name}")

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError(f"No data found in {file_path}")

    if "year" not in df.columns:
        raise ValueError("Feature data must contain a year column.")

    # The final year is the latest season represented in the
    # feature table. Predict the following calendar season.
    latest_year = int(df["year"].max())

    latest = df[df["year"] == latest_year].copy()

    if latest.empty:
        raise ValueError(f"No rows found for season {latest_year}")

    print(f"Latest feature season: {latest_year}")
    print(f"Prediction season: {latest_year + 1}")
    print(f"Entities to predict: {len(latest)}")

    return latest, latest_year + 1


# --------------------------------------------------
# BUILD MODEL INPUTS
# --------------------------------------------------

def get_feature_columns(df, id_column, name_column):
    excluded = {
        "year",
        id_column,
        name_column,
    }

    excluded.update(
        column for column in df.columns
        if column.startswith("target_")
    )

    return [
        column for column in df.columns
        if column not in excluded
    ]


def predict_metric(
    df,
    metric,
    feature_columns,
    prefix,
    id_column,
    name_column,
):
    model_results = {}

    model_types = ["ridge", "random_forest"]

    for model_type in model_types:
        model_path = (
            MODEL_DIR
            / f"{prefix}_{metric}_{model_type}.joblib"
        )

        if not model_path.exists():
            print(f"Model not found, skipping: {model_path.name}")
            continue

        model = joblib.load(model_path)

        # Support either a directly saved model or a dictionary package.
        if isinstance(model, dict):
            print(f"Loaded model package: {model_path.name}")
            print(f"Package keys: {list(model.keys())}")

            # Find the actual estimator inside the package.
            estimator_keys = [
                "model",
                "estimator",
                "pipeline",
                "best_model",
                "trained_model",
            ]

            estimator = None

            for key in estimator_keys:
                if key in model and hasattr(model[key], "predict"):
                    estimator = model[key]
                    break

            if estimator is None:
                raise ValueError(
                    f"Could not find a trained estimator in {model_path.name}. "
                    f"Available keys: {list(model.keys())}"
                )

            model = estimator

        # Use the feature order stored by the estimator when available.
        expected_features = getattr(
            model, "feature_names_in_", feature_columns
        )

        X = df.reindex(columns=expected_features)

        # Impute missing feature values using training-compatible
        # defaults only if the estimator can accept them.
        if X.isna().any().any():
            X = X.fillna(X.median(numeric_only=True)).fillna(0)

        predictions = model.predict(X)

        model_results[model_type] = predictions

    # Previous-season baseline: the previous year's observed metric.
    lag_column = f"{metric}_lag1"

    if lag_column in df.columns:
        model_results["previous_season_baseline"] = (
            df[lag_column].to_numpy()
        )

    if not model_results:
        print(f"No predictions generated for {metric}.")
        return None

    output = df[[id_column, name_column]].copy()

    for model_name, predictions in model_results.items():
        output[f"{metric}_{model_name}"] = predictions

    # Select the best model based on the historical model comparison
    # report, where lower MAE is better.
    report_path = REPORT_DIR / f"{prefix}_model_comparison.csv"

    if report_path.exists():
        report = pd.read_csv(report_path)
        metric_report = report[report["metric"] == metric]

        if not metric_report.empty:
            metric_report = metric_report.sort_values("mae")
            best_model = metric_report.iloc[0]["model"]

            prediction_column = f"{metric}_{best_model}"

            if prediction_column in output.columns:
                output[f"{metric}_selected_prediction"] = (
                    output[prediction_column]
                )
            else:
                output[f"{metric}_selected_prediction"] = (
                    output[f"{metric}_{next(iter(model_results))}"]
                )
        else:
            output[f"{metric}_selected_prediction"] = (
                output[f"{metric}_{next(iter(model_results))}"]
            )
    else:
        output[f"{metric}_selected_prediction"] = (
            output[f"{metric}_{next(iter(model_results))}"]
        )

    # Counts cannot be negative. Finishing/grid positions should be
    # positive when valid.
    selected = f"{metric}_selected_prediction"

    if metric in {"points", "podiums", "pole_starts", "wins"}:
        output[selected] = output[selected].clip(lower=0)

    if metric in LOWER_IS_BETTER:
        output[selected] = output[selected].clip(lower=1)

    return output


# --------------------------------------------------
# DRIVER PREDICTIONS
# --------------------------------------------------

def generate_driver_predictions():
    df, prediction_year = load_latest_season_features(
        DRIVER_FEATURES_FILE
    )

    feature_columns = get_feature_columns(
        df, DRIVER_ID, DRIVER_NAME
    )

    combined = df[[DRIVER_ID, DRIVER_NAME]].copy()

    for metric in METRICS:
        result = predict_metric(
            df=df,
            metric=metric,
            feature_columns=feature_columns,
            prefix="driver",
            id_column=DRIVER_ID,
            name_column=DRIVER_NAME,
        )

        if result is not None:
            prediction_columns = [
                column for column in result.columns
                if column not in {DRIVER_ID, DRIVER_NAME}
            ]

            combined = combined.merge(
                result[[DRIVER_ID, DRIVER_NAME] + prediction_columns],
                on=[DRIVER_ID, DRIVER_NAME],
                how="left",
            )

    combined.insert(0, "prediction_year", prediction_year)

    output_path = REPORT_DIR / "next_season_driver_predictions.csv"
    combined.to_csv(output_path, index=False)

    print(f"\nDriver predictions saved to: {output_path}")

    for metric in METRICS:
        column = f"{metric}_selected_prediction"

        if column not in combined.columns:
            continue

        ascending = metric in LOWER_IS_BETTER

        ranked = combined.sort_values(
            column, ascending=ascending
        ).head(3)

        print(f"\nTop 3 drivers — {metric.replace('_', ' ')}")
        print(
            ranked[
                [DRIVER_NAME, column]
            ].to_string(index=False)
        )


# --------------------------------------------------
# CONSTRUCTOR PREDICTIONS
# --------------------------------------------------

def generate_constructor_predictions():
    df, prediction_year = load_latest_season_features(
        CONSTRUCTOR_FEATURES_FILE
    )

    combined = df[[CONSTRUCTOR_ID, CONSTRUCTOR_NAME]].copy()

    for metric in CONSTRUCTOR_METRICS:
        result = predict_metric(
            df=df,
            metric=metric,
            feature_columns=get_feature_columns(
                df, CONSTRUCTOR_ID, CONSTRUCTOR_NAME
            ),
            prefix="constructor",
            id_column=CONSTRUCTOR_ID,
            name_column=CONSTRUCTOR_NAME,
        )

        if result is not None:
            prediction_columns = [
                column for column in result.columns
                if column not in {CONSTRUCTOR_ID, CONSTRUCTOR_NAME}
            ]

            combined = combined.merge(
                result[
                    [CONSTRUCTOR_ID, CONSTRUCTOR_NAME]
                    + prediction_columns
                ],
                on=[CONSTRUCTOR_ID, CONSTRUCTOR_NAME],
                how="left",
            )

    combined.insert(0, "prediction_year", prediction_year)

    output_path = (
        REPORT_DIR / "next_season_constructor_predictions.csv"
    )
    combined.to_csv(output_path, index=False)

    print(f"\nConstructor predictions saved to: {output_path}")

    for metric in CONSTRUCTOR_METRICS:
        column = f"{metric}_selected_prediction"

        if column not in combined.columns:
            continue

        ascending = metric in LOWER_IS_BETTER

        ranked = combined.sort_values(
            column, ascending=ascending
        ).head(3)

        print(f"\nTop 3 constructors — {metric.replace('_', ' ')}")
        print(
            ranked[
                [CONSTRUCTOR_NAME, column]
            ].to_string(index=False)
        )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("FORMULA 1 NEXT-SEASON PREDICTIONS")
    print("=" * 60)

    generate_driver_predictions()
    generate_constructor_predictions()

    print("\nPrediction pipeline complete.")
