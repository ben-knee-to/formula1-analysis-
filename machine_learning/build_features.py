
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():
    results = pd.read_csv(RAW_DIR / "results.csv")
    races = pd.read_csv(RAW_DIR / "races.csv")
    drivers = pd.read_csv(RAW_DIR / "drivers.csv")

    constructors_path = RAW_DIR / "constructors.csv"

    constructors = (
        pd.read_csv(constructors_path)
        if constructors_path.exists()
        else None
    )

    return results, races, drivers, constructors


# --------------------------------------------------
# BUILD HISTORICAL FEATURES
# --------------------------------------------------

def build_features():
    results, races, drivers, constructors = load_data()

    # Join each result to its race season
    race_columns = ["raceId", "year", "round", "circuitId"]

    df = results.merge(
        races[race_columns],
        on="raceId",
        how="left",
        validate="many_to_one",
    )

    # Attach driver details
    driver_columns = [
        column
        for column in [
            "driverId",
            "forename",
            "surname",
            "dob",
            "nationality",
        ]
        if column in drivers.columns
    ]

    df = df.merge(
        drivers[driver_columns],
        on="driverId",
        how="left",
        validate="many_to_one",
    )

    # Attach constructor name if available
    if constructors is not None:
        constructor_columns = [
            column
            for column in ["constructorId", "name"]
            if column in constructors.columns
        ]

        constructor_info = constructors[
            constructor_columns
        ].rename(columns={"name": "constructorName"})

        df = df.merge(
            constructor_info,
            on="constructorId",
            how="left",
            validate="many_to_one",
        )

    # Standardise numeric columns
    numeric_columns = [
        "year",
        "round",
        "grid",
        "positionOrder",
        "points",
        "laps",
        "driverId",
        "constructorId",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    # Keep rows with valid seasons and identifiers
    df = df.dropna(
        subset=["year", "raceId", "driverId"]
    ).copy()

    df["year"] = df["year"].astype(int)

    # Sort chronologically before creating historical features
    df = df.sort_values(
        ["driverId", "year", "round", "raceId"]
    ).reset_index(drop=True)

    # Race outcome labels
    df["isWin"] = (
        df["positionOrder"].eq(1).astype(int)
    )

    df["isPodium"] = (
        df["positionOrder"].between(1, 3).astype(int)
    )

    # Driver season summaries
    season_stats = (
        df.groupby(
            ["driverId", "year"],
            as_index=False,
        )
        .agg(
            season_points=("points", "sum"),
            season_wins=("isWin", "sum"),
            season_podiums=("isPodium", "sum"),
            season_entries=("raceId", "count"),
            average_grid=("grid", "mean"),
        )
    )

    season_stats = season_stats.sort_values(
        ["driverId", "year"]
    ).reset_index(drop=True)

    grouped = season_stats.groupby("driverId")

    # Previous-season information only
    season_stats["previous_points"] = (
        grouped["season_points"].shift(1)
    )

    season_stats["previous_wins"] = (
        grouped["season_wins"].shift(1)
    )

    season_stats["previous_podiums"] = (
        grouped["season_podiums"].shift(1)
    )

    # Rolling history excludes the current season
    season_stats["points_last_3"] = (
        season_stats.groupby("driverId")["season_points"]
        .transform(
            lambda values: (
                values.shift(1)
                .rolling(3, min_periods=1)
                .mean()
            )
        )
    )

    season_stats["wins_last_3"] = (
        season_stats.groupby("driverId")["season_wins"]
        .transform(
            lambda values: (
                values.shift(1)
                .rolling(3, min_periods=1)
                .sum()
            )
        )
    )

    # Merge historical season features onto each race entry
    df = df.merge(
        season_stats,
        on=["driverId", "year"],
        how="left",
        validate="many_to_one",
    )

    # Driver age at the start of the season
    if "dob" in df.columns:
        df["dob"] = pd.to_datetime(
            df["dob"],
            errors="coerce",
        )

        season_start = pd.to_datetime(
            df["year"].astype(str) + "-01-01",
            errors="coerce",
        )

        df["driver_age"] = (
            (season_start - df["dob"]).dt.days / 365.25
        )

    # Circuit is a pre-race feature
    df["circuitId"] = df["circuitId"].astype("Int64")

    # Race prediction targets
    df["target_win"] = df["isWin"]
    df["target_podium"] = df["isPodium"]

    # Save the feature dataset
    output_path = (
        PROCESSED_DIR / "f1_ml_features.csv"
    )

    df.to_csv(output_path, index=False)

    print("=" * 55)
    print("FORMULA 1 MACHINE LEARNING FEATURES")
    print("=" * 55)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Seasons: {df['year'].min()}–{df['year'].max()}")
    print(f"Output: {output_path}")

    print("\nAvailable feature columns:")
    print(
        [
            "grid",
            "circuitId",
            "driver_age",
            "previous_points",
            "previous_wins",
            "previous_podiums",
            "points_last_3",
            "wins_last_3",
        ]
    )

    print("\nMissing historical feature values:")
    print(
        df[
            [
                "previous_points",
                "previous_wins",
                "previous_podiums",
                "points_last_3",
                "wins_last_3",
            ]
        ].isna().sum()
    )

    return df


if __name__ == "__main__":
    build_features()
