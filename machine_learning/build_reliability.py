
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("FORMULA 1 RELIABILITY FEATURE ENGINEERING")
print("=" * 60)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

results = pd.read_csv(RAW_DIR / "results.csv", low_memory=False)
races = pd.read_csv(RAW_DIR / "races.csv", low_memory=False)
drivers = pd.read_csv(RAW_DIR / "drivers.csv", low_memory=False)
statuses = pd.read_csv(RAW_DIR / "status.csv", low_memory=False)

# --------------------------------------------------
# MERGE RACE, DRIVER AND STATUS INFORMATION
# --------------------------------------------------

df = results.merge(
    races[["raceId", "year", "round", "date", "circuitId"]],
    on="raceId",
    how="left",
)

df = df.merge(
    drivers[["driverId", "dob"]],
    on="driverId",
    how="left",
)

df = df.merge(
    statuses[["statusId", "status"]],
    on="statusId",
    how="left",
)

df["status"] = df["status"].fillna("Unknown").astype(str)
df["status_clean"] = df["status"].str.strip().str.lower()

# --------------------------------------------------
# DEFINE ELIGIBLE RACE STARTERS
# --------------------------------------------------

# These statuses represent entries that did not start the race
# or did not qualify for the race. Exclude them from this model.
non_starter_patterns = (
    r"did not start|did not qualify|did not prequalify|"
    r"failed to qualify|withdrawn|not started|dns"
)

df = df[
    ~df["status_clean"].str.contains(
        non_starter_patterns,
        regex=True,
        na=False,
    )
].copy()

# --------------------------------------------------
# DEFINE FINISH AND DNF TARGETS
# --------------------------------------------------

# In this dataset, "Finished" and "+N Lap(s)" are classified
# finishes. Other eligible outcomes are treated as non-finishes.
classified_finish = (
    df["status_clean"].eq("finished")
    | df["status_clean"].str.match(
        r"^\+\s*\d+\s*lap(?:s)?$",
        na=False,
    )
)

df["target_dnf"] = (~classified_finish).astype(int)

# --------------------------------------------------
# CREATE PRE-RACE FEATURES
# --------------------------------------------------

df["dob"] = pd.to_datetime(df["dob"], errors="coerce")
df["date"] = pd.to_datetime(df["date"], errors="coerce")

df["driver_age"] = (
    (df["date"] - df["dob"]).dt.days / 365.25
)

# Sort chronologically so historical features never use
# outcomes from later races.
df = df.sort_values(
    ["year", "round", "raceId", "driverId"]
).reset_index(drop=True)

# Number of earlier entries for each driver and constructor.
df["driver_previous_starts"] = (
    df.groupby("driverId").cumcount()
)

df["constructor_previous_entries"] = (
    df.groupby("constructorId").cumcount()
)

# Historical DNF rates use only previous race entries.
df["driver_prior_dnf_rate"] = (
    df.groupby("driverId")["target_dnf"]
    .transform(lambda s: s.shift(1).expanding().mean())
)

df["constructor_prior_dnf_rate"] = (
    df.groupby("constructorId")["target_dnf"]
    .transform(lambda s: s.shift(1).expanding().mean())
)

# --------------------------------------------------
# SELECT MODEL DATA
# --------------------------------------------------

feature_columns = [
    "year",
    "grid",
    "circuitId",
    "driverId",
    "constructorId",
    "driver_age",
    "driver_previous_starts",
    "constructor_previous_entries",
    "driver_prior_dnf_rate",
    "constructor_prior_dnf_rate",
]

output_columns = [
    "raceId",
    "year",
    "round",
    "driverId",
    "constructorId",
    "status",
    "target_dnf",
] + feature_columns

# Remove duplicate column names while preserving order.
output_columns = list(dict.fromkeys(output_columns))

model_df = df[output_columns].copy()

output_path = PROCESSED_DIR / "f1_reliability_features.csv"
model_df.to_csv(output_path, index=False)

# --------------------------------------------------
# REPORT
# --------------------------------------------------

print(f"\nEligible race entries: {len(model_df):,}")
print(
    f"Seasons: {model_df['year'].min()}–"
    f"{model_df['year'].max()}"
)

print("\nTarget distribution:")
print(
    model_df["target_dnf"]
    .map({0: "Classified finish", 1: "Did not finish"})
    .value_counts()
)

print("\nDNF rate:")
print(f"{model_df['target_dnf'].mean():.2%}")

print("\nMissing historical feature values:")
print(
    model_df[
        [
            "driver_prior_dnf_rate",
            "constructor_prior_dnf_rate",
        ]
    ].isna().sum()
)

print(f"\nSaved dataset: {output_path}")
print("\nFeature engineering complete.")
