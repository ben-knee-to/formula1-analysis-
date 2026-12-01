
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load the raw data
# --------------------------------------------------

print("Loading Formula 1 datasets...")

results = pd.read_csv(RAW_DIR / "results.csv", low_memory=False)
races = pd.read_csv(RAW_DIR / "races.csv", low_memory=False)
drivers = pd.read_csv(RAW_DIR / "drivers.csv", low_memory=False)
constructors = pd.read_csv(
    RAW_DIR / "constructors.csv",
    low_memory=False
)

# Add the season to each race result.
results = results.merge(
    races[["raceId", "year"]],
    on="raceId",
    how="left",
    validate="many_to_one"
)

results["year"] = pd.to_numeric(results["year"], errors="coerce")
results["points"] = pd.to_numeric(
    results["points"], errors="coerce"
).fillna(0)

results["grid"] = pd.to_numeric(
    results["grid"], errors="coerce"
)

results["positionOrder"] = pd.to_numeric(
    results["positionOrder"], errors="coerce"
)

results = results.dropna(subset=["year", "driverId", "constructorId"])
results["year"] = results["year"].astype(int)

print(f"Race-result rows loaded: {len(results):,}")
print(
    f"Seasons available: "
    f"{results['year'].min()}–{results['year'].max()}"
)


# --------------------------------------------------
# 3. Build driver-season statistics
# --------------------------------------------------

print("\nBuilding driver-season statistics...")

driver_stats = (
    results.groupby(["year", "driverId"], as_index=False)
    .agg(
        races_entered=("raceId", "nunique"),
        points=("points", "sum"),
        wins=("positionOrder", lambda x: (x == 1).sum()),
        podiums=("positionOrder", lambda x: x.isin([1, 2, 3]).sum()),
        pole_starts=("grid", lambda x: (x == 1).sum()),
        average_grid=("grid", lambda x: x[x > 0].mean()),
        average_finish=("positionOrder", "mean"),
        best_finish=("positionOrder", "min"),
    )
)

# Championship position based on season points.
driver_stats["championship_position"] = (
    driver_stats.groupby("year")["points"]
    .rank(method="min", ascending=False)
    .astype(int)
)

driver_stats = driver_stats.merge(
    drivers[["driverId", "driverRef", "forename", "surname"]],
    on="driverId",
    how="left",
    validate="many_to_one"
)

driver_stats["driver_name"] = (
    driver_stats["forename"].fillna("")
    + " "
    + driver_stats["surname"].fillna("")
).str.strip()

driver_stats = driver_stats.sort_values(
    ["year", "championship_position", "driverId"]
)

driver_output = PROCESSED_DIR / "f1_driver_season_stats.csv"
driver_stats.to_csv(driver_output, index=False)


# --------------------------------------------------
# 4. Build constructor-season statistics
# --------------------------------------------------

print("\nBuilding constructor-season statistics...")

constructor_stats = (
    results.groupby(["year", "constructorId"], as_index=False)
    .agg(
        races_entered=("raceId", "nunique"),
        points=("points", "sum"),
        wins=("positionOrder", lambda x: (x == 1).sum()),
        podiums=("positionOrder", lambda x: x.isin([1, 2, 3]).sum()),
        pole_starts=("grid", lambda x: (x == 1).sum()),
        average_grid=("grid", lambda x: x[x > 0].mean()),
        average_finish=("positionOrder", "mean"),
        best_finish=("positionOrder", "min"),
    )
)

constructor_stats["championship_position"] = (
    constructor_stats.groupby("year")["points"]
    .rank(method="min", ascending=False)
    .astype(int)
)

constructor_stats = constructor_stats.merge(
    constructors[["constructorId", "constructorRef", "name"]],
    on="constructorId",
    how="left",
    validate="many_to_one"
)

constructor_stats = constructor_stats.sort_values(
    ["year", "championship_position", "constructorId"]
)

constructor_output = (
    PROCESSED_DIR / "f1_constructor_season_stats.csv"
)
constructor_stats.to_csv(constructor_output, index=False)


# --------------------------------------------------
# 5. Basic data-quality checks
# --------------------------------------------------

print("\nChecking the generated datasets...")

for label, data, entity_column in [
    ("Drivers", driver_stats, "driverId"),
    ("Constructors", constructor_stats, "constructorId"),
]:
    duplicate_count = data.duplicated(
        subset=["year", entity_column]
    ).sum()

    print(f"\n{label}:")
    print(f"Rows: {len(data):,}")
    print(f"Columns: {len(data.columns)}")
    print(f"Duplicate season/entity records: {duplicate_count}")
    print(f"Missing values:\n{data.isna().sum().to_string()}")

print("\nDriver season statistics saved to:")
print(driver_output)

print("\nConstructor season statistics saved to:")
print(constructor_output)

print("\nSeason-level dataset creation completed.")
