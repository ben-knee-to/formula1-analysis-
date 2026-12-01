
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. Project paths and settings
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

DRIVER_INPUT = PROCESSED_DIR / "f1_driver_season_stats.csv"
CONSTRUCTOR_INPUT = PROCESSED_DIR / "f1_constructor_season_stats.csv"

DRIVER_OUTPUT = PROCESSED_DIR / "f1_driver_prediction_features.csv"
CONSTRUCTOR_OUTPUT = (
    PROCESSED_DIR / "f1_constructor_prediction_features.csv"
)

# Metrics available from each historical season.
METRICS = [
    "races_entered",
    "points",
    "wins",
    "podiums",
    "pole_starts",
    "average_grid",
    "average_finish",
    "best_finish",
    "championship_position",
]

# These metrics are counts or totals.
# Missing seasons contribute zero to these rolling totals.
COUNT_METRICS = [
    "races_entered",
    "points",
    "wins",
    "podiums",
    "pole_starts",
]


# --------------------------------------------------
# 2. Build historical features for one entity type
# --------------------------------------------------

def build_prediction_features(
    input_path,
    output_path,
    entity_id,
    entity_name_columns,
    entity_label,
):
    print(f"\nBuilding {entity_label} prediction features...")

    stats = pd.read_csv(input_path, low_memory=False)

    stats["year"] = pd.to_numeric(stats["year"], errors="coerce")
    stats = stats.dropna(subset=["year", entity_id]).copy()
    stats["year"] = stats["year"].astype(int)

    stats = stats.sort_values([entity_id, "year"])

    # The target row represents the season we want to predict.
    target = stats[
        ["year", entity_id] + entity_name_columns + METRICS
    ].copy()

    target = target.rename(
        columns={metric: f"target_{metric}" for metric in METRICS}
    )

    # --------------------------------------------------
    # Create lag features using only earlier seasons.
    # Lag 1 = immediately preceding calendar season.
    # Lag 2 = two seasons earlier.
    # Lag 3 = three seasons earlier.
    # --------------------------------------------------

    for lag in (1, 2, 3):
        historical = stats[
            ["year", entity_id] + METRICS
        ].copy()

        historical["year"] = historical["year"] + lag

        historical = historical.rename(
            columns={
                metric: f"{metric}_lag{lag}"
                for metric in METRICS
            }
        )

        target = target.merge(
            historical,
            on=["year", entity_id],
            how="left",
            validate="one_to_one",
        )

    # --------------------------------------------------
    # Require participation in the immediately preceding
    # calendar season.
    # --------------------------------------------------

    target = target.dropna(subset=["points_lag1"]).copy()

    # --------------------------------------------------
    # Create rolling three-calendar-season features.
    # Missing seasons contribute zero to count totals.
    # Average performance metrics use available seasons.
    # --------------------------------------------------

    for metric in METRICS:
        lag_columns = [
            f"{metric}_lag1",
            f"{metric}_lag2",
            f"{metric}_lag3",
        ]

        if metric in COUNT_METRICS:
            target[f"{metric}_3yr_total"] = (
                target[lag_columns].fillna(0).sum(axis=1)
            )

            target[f"{metric}_3yr_average"] = (
                target[f"{metric}_3yr_total"] / 3
            )

        else:
            target[f"{metric}_3yr_average"] = (
                target[lag_columns].mean(axis=1)
            )

    # --------------------------------------------------
    # Add useful trend features.
    # Positive changes in counts generally indicate
    # improving results; position changes need context.
    # --------------------------------------------------

    for metric in ["points", "wins", "podiums", "pole_starts"]:
        target[f"{metric}_yearly_change"] = (
            target[f"{metric}_lag1"] - target[f"{metric}_lag2"]
        )

    # Keep the data chronological.
    target = target.sort_values(["year", entity_id]).reset_index(
        drop=True
    )

    target.to_csv(output_path, index=False)

    # --------------------------------------------------
    # Report results
    # --------------------------------------------------

    print(f"Output: {output_path}")
    print(f"Rows: {len(target):,}")
    print(f"Columns: {len(target.columns)}")
    print(
        f"Target seasons: {target['year'].min()}–"
        f"{target['year'].max()}"
    )

    duplicate_count = target.duplicated(
        subset=["year", entity_id]
    ).sum()

    print(f"Duplicate season/entity rows: {duplicate_count}")

    print("\nTarget columns:")
    print([f"target_{metric}" for metric in METRICS])

    print("\nSample records:")
    display_columns = (
        ["year", entity_id]
        + entity_name_columns
        + [
            "points_lag1",
            "podiums_lag1",
            "pole_starts_lag1",
            "points_3yr_total",
            "target_points",
            "target_podiums",
        ]
    )

    print(target[display_columns].head(5).to_string(index=False))

    return target


# --------------------------------------------------
# 3. Build driver features
# --------------------------------------------------

driver_features = build_prediction_features(
    input_path=DRIVER_INPUT,
    output_path=DRIVER_OUTPUT,
    entity_id="driverId",
    entity_name_columns=["driver_name"],
    entity_label="driver",
)


# --------------------------------------------------
# 4. Build constructor features
# --------------------------------------------------

constructor_features = build_prediction_features(
    input_path=CONSTRUCTOR_INPUT,
    output_path=CONSTRUCTOR_OUTPUT,
    entity_id="constructorId",
    entity_name_columns=["name"],
    entity_label="constructor",
)


# --------------------------------------------------
# 5. Final summary
# --------------------------------------------------

print("\n" + "=" * 55)
print("PREDICTION FEATURE BUILD COMPLETE")
print("=" * 55)

print(f"Driver dataset: {DRIVER_OUTPUT}")
print(f"Constructor dataset: {CONSTRUCTOR_OUTPUT}")
print("\nOnly entities with data in the preceding calendar")
print("season are included.")
print("Future-season results are stored as target columns.")
