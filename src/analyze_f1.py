"""Formula 1 Performance & Reliability Analytics.

Run from the project root:
    python src/analyze_f1.py

The analysis supports the historical Formula 1 World Championship dataset
(1950–2020) distributed as relational CSV files.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
CHART_DIR = ROOT / "visualisations"
DATASET_SLUG = "benito/formula-1-world-championship-1950-2020"

sns.set_theme()


def find_csv(stems: list[str]) -> Optional[Path]:
    """Find a CSV by one of its possible stems, case-insensitively."""
    if not RAW_DIR.exists():
        return None
    candidates = {p.stem.lower(): p for p in RAW_DIR.rglob("*.csv")}
    for stem in stems:
        if stem.lower() in candidates:
            return candidates[stem.lower()]
    return None


def ensure_data() -> None:
    """Download with KaggleHub only when no CSV files are present locally."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if any(RAW_DIR.rglob("*.csv")):
        return
    try:
        import kagglehub
        downloaded = Path(kagglehub.dataset_download(DATASET_SLUG))
        csvs = list(downloaded.rglob("*.csv"))
        if not csvs:
            raise FileNotFoundError(f"No CSV files found under {downloaded}")
        for source in csvs:
            target = RAW_DIR / source.name
            if not target.exists():
                target.write_bytes(source.read_bytes())
        print(f"Downloaded dataset files to {RAW_DIR}")
    except Exception as exc:
        raise RuntimeError(
            "No CSVs were found in data/raw and KaggleHub could not download the dataset. "
            "Download the dataset manually from Kaggle, extract its CSV files into data/raw, "
            f"then rerun. Original error: {exc}"
        ) from exc


def load_table(stems: list[str], required: bool = True) -> Optional[pd.DataFrame]:
    path = find_csv(stems)
    if path is None:
        if required:
            raise FileNotFoundError(
                f"Could not find any of these files in {RAW_DIR}: {', '.join(stems)}. "
                "Put the dataset CSV files in data/raw."
            )
        return None
    df = pd.read_csv(path, low_memory=False)
    print(f"Loaded {path.name}: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def classify_status(value: object) -> str:
    """Approximate DNF category from status text; review before publication."""
    if pd.isna(value):
        return "Unknown"
    text = str(value).strip().lower()
    if text in {"finished", "+1 lap", "+2 laps", "+3 laps", "+4 laps", "+5 laps"}:
        return "Finished / classified"
    if "lap" in text and text.startswith("+"):
        return "Finished / classified"

    driver_terms = [
        "accident", "collision", "spun off", "disqualified", "driver",
        "injured", "ill", "excluded", "did not qualify", "not qualified",
        "withdrawn", "penalty", "disallowed"
    ]
    mechanical_terms = [
        "engine", "gearbox", "transmission", "hydraulic", "electrical",
        "suspension", "brake", "clutch", "fuel", "oil", "water",
        "radiator", "overheating", "tyre", "tire", "wheel", "differential",
        "driveshaft", "exhaust", "mechanical", "technical", "throttle",
        "ignition", "alternator", "battery", "cooling", "pressure", "pump"
    ]
    if any(term in text for term in driver_terms):
        return "Likely driver / sporting"
    if any(term in text for term in mechanical_terms):
        return "Likely mechanical"
    if "retired" in text:
        return "Retired - cause unspecified"
    if "finished" in text or "classified" in text:
        return "Finished / classified"
    return "Other / unclear"


def save_plot(path: Path, aliases: tuple[str, ...] = ()) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    for name in aliases:
        plt.savefig(CHART_DIR / name, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    ensure_data()

    races = load_table(["races"])
    results = load_table(["results"])
    drivers = load_table(["drivers"])
    status = load_table(["status"])
    constructors = load_table(["constructors"], required=False)
    circuits = load_table(["circuits"], required=False)
    qualifying = load_table(["qualifying"], required=False)

    # Normalize common data types and remove duplicate source rows.
    for df, cols in [
        (races, ["raceId", "year", "round", "circuitId"]),
        (results, ["raceId", "driverId", "constructorId", "statusId", "grid", "positionOrder"]),
        (drivers, ["driverId"]),
        (status, ["statusId"]),
        (qualifying, ["raceId", "driverId", "constructorId", "number", "position"]),
    ]:
        if df is None:
            continue
        for col in cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

    races = races.drop_duplicates(subset=["raceId"])
    results = results.drop_duplicates(subset=["raceId", "driverId", "constructorId"])
    drivers = drivers.drop_duplicates(subset=["driverId"])
    status = status.drop_duplicates(subset=["statusId"])

    # Add race, driver, status, constructor and circuit labels where available.
    race_cols = [c for c in ["raceId", "year", "round", "circuitId", "name", "date"] if c in races.columns]
    race_lookup = races[race_cols].rename(columns={"name": "race_name"})
    enriched = results.merge(race_lookup, on="raceId", how="left", validate="many_to_one")

    driver_cols = [c for c in ["driverId", "driverRef", "number", "code", "forename", "surname", "dob", "nationality"] if c in drivers.columns]
    enriched = enriched.merge(drivers[driver_cols], on="driverId", how="left", validate="many_to_one")
    if {"forename", "surname"}.issubset(enriched.columns):
        enriched["driver_name"] = (
            enriched["forename"].fillna("").astype(str).str.strip() + " " +
            enriched["surname"].fillna("").astype(str).str.strip()
        ).str.strip()

    status_lookup = status[[c for c in ["statusId", "status"] if c in status.columns]]
    enriched = enriched.merge(status_lookup, on="statusId", how="left", validate="many_to_one")
    enriched["status"] = enriched["status"].fillna("Unknown")
    enriched["status_category"] = enriched["status"].apply(classify_status)

    if constructors is not None and "constructorId" in constructors.columns:
        ccols = [c for c in ["constructorId", "name", "nationality"] if c in constructors.columns]
        enriched = enriched.merge(
            constructors[ccols].rename(columns={"name": "constructor_name", "nationality": "constructor_nationality"}),
            on="constructorId", how="left", validate="many_to_one"
        )
    if circuits is not None and "circuitId" in circuits.columns:
        circols = [c for c in ["circuitId", "name", "location", "country"] if c in circuits.columns]
        enriched = enriched.merge(
            circuits[circols].rename(columns={"name": "circuit_name"}),
            on="circuitId", how="left", validate="many_to_one"
        )

    # Numeric output fields.
    for col in ["positionOrder", "grid", "points", "laps", "milliseconds", "fastestLapSpeed"]:
        if col in enriched.columns:
            enriched[col] = pd.to_numeric(enriched[col], errors="coerce")
    if "positionOrder" in enriched.columns and "grid" in enriched.columns:
        # Positive = moved forward; grid 0 usually means no recorded grid position.
        enriched["positions_gained"] = np.where(
            enriched["grid"].gt(0) & enriched["positionOrder"].notna(),
            enriched["grid"] - enriched["positionOrder"], np.nan
        )
    enriched["is_win"] = enriched.get("positionOrder", pd.Series(index=enriched.index, dtype=float)).eq(1).astype(int)
    enriched["is_podium"] = enriched.get("positionOrder", pd.Series(index=enriched.index, dtype=float)).between(1, 3).astype(int)
    enriched["is_dnf_like"] = (~enriched["status_category"].eq("Finished / classified")).astype(int)

    enriched.to_csv(PROCESSED_DIR / "f1_results_enriched.csv", index=False)
    legacy = enriched.copy()
    for old, new in {
        "driver_name": "driverName", "constructor_name": "constructorName",
        "constructor_nationality": "constructorNationality", "race_name": "name",
        "is_win": "isWin", "is_podium": "isPodium", "is_dnf_like": "isDNF"
    }.items():
        if old in legacy.columns:
            legacy[new] = legacy[old]
    legacy.to_csv(PROCESSED_DIR / "f1_results_clean.csv", index=False)

    # Race volume by season.
    races_per_year = races.groupby("year", as_index=False).agg(race_count=("raceId", "nunique"))
    races_per_year.to_csv(PROCESSED_DIR / "races_per_year.csv", index=False)
    races_per_year.rename(columns={"race_count": "raceCount"}).to_csv(
        PROCESSED_DIR / "races_per_season.csv", index=False)

    # Driver season summary.
    group_cols = [c for c in ["year", "driverId", "driver_name"] if c in enriched.columns]
    agg = {}
    if "raceId" in enriched.columns: agg["races_entered"] = ("raceId", "nunique")
    if "points" in enriched.columns: agg["points"] = ("points", "sum")
    if "is_win" in enriched.columns: agg["wins"] = ("is_win", "sum")
    if "is_podium" in enriched.columns: agg["podiums"] = ("is_podium", "sum")
    if "positionOrder" in enriched.columns: agg["average_finish"] = ("positionOrder", "mean")
    if "grid" in enriched.columns: agg["average_grid"] = ("grid", lambda s: s[s > 0].mean())
    if "is_dnf_like" in enriched.columns: agg["dnf_like_count"] = ("is_dnf_like", "sum")
    if group_cols and agg:
        driver_season = enriched.groupby(group_cols, dropna=False, as_index=False).agg(**agg)
        driver_season.to_csv(PROCESSED_DIR / "driver_season_summary.csv", index=False)
        driver_season.rename(columns={
            "driver_name": "driverName", "dnf_like_count": "dnfs"
        }).to_csv(PROCESSED_DIR / "season_driver_performance.csv", index=False)
    else:
        driver_season = pd.DataFrame()

    # Status / reliability summaries.
    if "year" in enriched.columns:
        dnf_by_year = enriched.groupby("year", as_index=False).agg(
            race_entries=("raceId", "count"),
            dnf_like_count=("is_dnf_like", "sum")
        )
        dnf_by_year["dnf_like_rate_pct"] = np.where(
            dnf_by_year["race_entries"] > 0,
            100 * dnf_by_year["dnf_like_count"] / dnf_by_year["race_entries"], 0
        )
        dnf_by_year.to_csv(PROCESSED_DIR / "dnf_summary_by_year.csv", index=False)
        dnf_by_year.rename(columns={
            "race_entries": "starts", "dnf_like_count": "dnfs",
            "dnf_like_rate_pct": "dnfRate"
        }).to_csv(PROCESSED_DIR / "season_reliability.csv", index=False)

    status_summary = enriched.groupby(["status", "status_category"], dropna=False, as_index=False).agg(
        entries=("raceId", "count")
    ).sort_values("entries", ascending=False)
    status_summary.to_csv(PROCESSED_DIR / "status_classification_summary.csv", index=False)
    retirement_reasons = (enriched.loc[enriched["is_dnf_like"].eq(1)]
        .groupby("status", dropna=False).size().reset_index(name="count")
        .sort_values("count", ascending=False))
    retirement_reasons.to_csv(PROCESSED_DIR / "retirement_reasons.csv", index=False)

    if "driver_name" in enriched.columns:
        wins = (enriched[enriched["positionOrder"].eq(1)]
                .groupby("driver_name").size().sort_values(ascending=False).head(10)
                .rename("wins").reset_index())
        wins.to_csv(PROCESSED_DIR / "top_drivers_wins.csv", index=False)

        podiums = (enriched[enriched["positionOrder"].between(1, 3)]
                   .groupby("driver_name").size().sort_values(ascending=False).head(10)
                   .rename("podiums").reset_index())
        podiums.to_csv(PROCESSED_DIR / "top_drivers_podiums.csv", index=False)

    # ------------------------------------------------------------------
    # Additional analytical output tables. These are additive: existing
    # outputs and their columns above are intentionally left unchanged.
    # ------------------------------------------------------------------
    if "driver_name" in enriched.columns:
        driver_group = [c for c in ["driverId", "driver_name", "nationality"] if c in enriched.columns]
        driver_agg = {
            "race_starts": ("raceId", "count"),
            "career_wins": ("is_win", "sum"),
            "career_podiums": ("is_podium", "sum"),
            "career_points": ("points", "sum") if "points" in enriched.columns else ("is_win", "sum"),
            "average_finish": ("positionOrder", "mean") if "positionOrder" in enriched.columns else ("is_win", "mean"),
            "dnf_like_count": ("is_dnf_like", "sum"),
        }
        if "grid" in enriched.columns:
            driver_agg["average_grid"] = ("grid", lambda x: x[x > 0].mean())
        driver_career = enriched.groupby(driver_group, dropna=False, as_index=False).agg(**driver_agg)
        driver_career["dnf_like_rate_pct"] = np.where(
            driver_career["race_starts"] > 0,
            100 * driver_career["dnf_like_count"] / driver_career["race_starts"], 0
        )
        driver_career = driver_career.sort_values(["career_wins", "career_points"], ascending=False)
        driver_career.to_csv(PROCESSED_DIR / "driver_career_summary.csv", index=False)
        driver_career.rename(columns={
            "driver_name": "driverName", "race_starts": "starts",
            "career_wins": "wins", "career_podiums": "podiums",
            "career_points": "totalPoints", "average_grid": "averageGrid",
            "average_finish": "averageFinish", "dnf_like_count": "dnfs"
        }).to_csv(PROCESSED_DIR / "driver_performance.csv", index=False)

    if "constructor_name" in enriched.columns:
        constructor_group = [c for c in ["constructorId", "constructor_name", "constructor_nationality"] if c in enriched.columns]
        constructor_agg = {
            "race_entries": ("raceId", "count"),
            "career_wins": ("is_win", "sum"),
            "career_podiums": ("is_podium", "sum"),
            "career_points": ("points", "sum") if "points" in enriched.columns else ("is_win", "sum"),
            "average_finish": ("positionOrder", "mean") if "positionOrder" in enriched.columns else ("is_win", "mean"),
            "dnf_like_count": ("is_dnf_like", "sum"),
        }
        constructor_career = enriched.groupby(constructor_group, dropna=False, as_index=False).agg(**constructor_agg)
        constructor_career["dnf_like_rate_pct"] = np.where(
            constructor_career["race_entries"] > 0,
            100 * constructor_career["dnf_like_count"] / constructor_career["race_entries"], 0
        )
        constructor_career = constructor_career.sort_values(["career_wins", "career_points"], ascending=False)
        constructor_career.to_csv(PROCESSED_DIR / "constructor_career_summary.csv", index=False)
        constructor_career.rename(columns={
            "constructor_name": "constructorName", "race_entries": "starts",
            "career_wins": "wins", "career_podiums": "podiums",
            "career_points": "totalPoints", "dnf_like_count": "dnfs"
        }).to_csv(PROCESSED_DIR / "constructor_performance.csv", index=False)

        season_group = [c for c in ["year", "constructorId", "constructor_name"] if c in enriched.columns]
        season_agg = {
            "race_entries": ("raceId", "count"),
            "points": ("points", "sum") if "points" in enriched.columns else ("is_win", "sum"),
            "wins": ("is_win", "sum"),
            "podiums": ("is_podium", "sum"),
            "average_finish": ("positionOrder", "mean") if "positionOrder" in enriched.columns else ("is_win", "mean"),
            "dnf_like_count": ("is_dnf_like", "sum"),
        }
        constructor_season = enriched.groupby(season_group, dropna=False, as_index=False).agg(**season_agg)
        constructor_season["dnf_like_rate_pct"] = np.where(
            constructor_season["race_entries"] > 0,
            100 * constructor_season["dnf_like_count"] / constructor_season["race_entries"], 0
        )
        constructor_season.to_csv(PROCESSED_DIR / "constructor_season_summary.csv", index=False)

    # Qualifying analysis is optional because some historical datasets omit it.
    pole_driver_races = None
    if qualifying is not None and {"raceId", "driverId"}.issubset(qualifying.columns):
        q = qualifying.copy()
        if "position" in q.columns:
            q["position"] = pd.to_numeric(q["position"], errors="coerce")
        if "position" in q.columns:
            q.to_csv(PROCESSED_DIR / "qualifying_summary.csv", index=False)
            pole_driver_races = q[q["position"].eq(1)][["raceId", "driverId"]].drop_duplicates()
    if pole_driver_races is None:
        # Fallback: grid position 1 is a proxy for pole position, not a full
        # qualifying result. This keeps the analysis usable without qualifying.csv.
        if {"raceId", "driverId", "grid"}.issubset(enriched.columns):
            pole_driver_races = enriched[enriched["grid"].eq(1)][["raceId", "driverId"]].drop_duplicates()
            pole_driver_races.to_csv(PROCESSED_DIR / "qualifying_summary.csv", index=False)

    if pole_driver_races is not None and {"raceId", "driverId", "positionOrder"}.issubset(enriched.columns):
        pole_results = pole_driver_races.merge(
            enriched[[c for c in ["raceId", "driverId", "year", "driver_name", "constructor_name", "positionOrder", "is_win"] if c in enriched.columns]],
            on=["raceId", "driverId"], how="left"
        )
        if "year" in pole_results.columns:
            pole_by_year = pole_results.groupby("year", as_index=False).agg(
                pole_starts=("raceId", "nunique"), pole_wins=("is_win", "sum")
            )
            pole_by_year["pole_to_win_rate_pct"] = np.where(
                pole_by_year["pole_starts"] > 0, 100 * pole_by_year["pole_wins"] / pole_by_year["pole_starts"], 0
            )
            pole_by_year.to_csv(PROCESSED_DIR / "pole_to_win_summary.csv", index=False)
        if "driver_name" in pole_results.columns:
            pole_by_driver = pole_results.groupby("driver_name", as_index=False).agg(
                pole_starts=("raceId", "nunique"), pole_wins=("is_win", "sum")
            )
            pole_by_driver["pole_to_win_rate_pct"] = np.where(
                pole_by_driver["pole_starts"] > 0, 100 * pole_by_driver["pole_wins"] / pole_by_driver["pole_starts"], 0
            )
            pole_by_driver.to_csv(PROCESSED_DIR / "pole_to_win_by_driver.csv", index=False)

    if "positions_gained" in enriched.columns:
        pos_group = [c for c in ["driverId", "driver_name"] if c in enriched.columns]
        if pos_group:
            positions_summary = enriched.groupby(pos_group, dropna=False, as_index=False).agg(
                races_with_grid=("positions_gained", "count"),
                average_positions_gained=("positions_gained", "mean"),
                total_positions_gained=("positions_gained", "sum"),
            ).sort_values("average_positions_gained", ascending=False)
            positions_summary.to_csv(PROCESSED_DIR / "positions_gained_lost_summary.csv", index=False)
        if "constructor_name" in enriched.columns:
            constructor_positions = enriched.groupby("constructor_name", dropna=False, as_index=False).agg(
                races_with_grid=("positions_gained", "count"),
                average_positions_gained=("positions_gained", "mean"),
                total_positions_gained=("positions_gained", "sum"),
            ).sort_values("average_positions_gained", ascending=False)
            constructor_positions.to_csv(PROCESSED_DIR / "constructor_positions_gained_lost_summary.csv", index=False)

    if "circuit_name" in enriched.columns:
        circuit_group = [c for c in ["circuitId", "circuit_name", "location", "country"] if c in enriched.columns]
        circuit_summary = enriched.groupby(circuit_group, dropna=False, as_index=False).agg(
            race_entries=("raceId", "count"),
            races_hosted=("raceId", "nunique"),
            wins=("is_win", "sum"),
            podiums=("is_podium", "sum"),
            average_finish=("positionOrder", "mean"),
        )
        circuit_summary.to_csv(PROCESSED_DIR / "circuit_summary.csv", index=False)

    if "country" in enriched.columns:
        country_summary = enriched.groupby("country", dropna=False, as_index=False).agg(
            race_entries=("raceId", "count"),
            races_hosted=("raceId", "nunique"),
            wins=("is_win", "sum"),
            podiums=("is_podium", "sum"),
            average_finish=("positionOrder", "mean"),
        ).sort_values("races_hosted", ascending=False)
        country_summary.to_csv(PROCESSED_DIR / "country_summary.csv", index=False)

    # Basic data-quality audit. Existing analysis outputs are not changed.
    quality_rows = []
    for table_name, frame in [("races", races), ("results", results), ("drivers", drivers),
                              ("status", status), ("constructors", constructors),
                              ("circuits", circuits), ("qualifying", qualifying)]:
        if frame is None:
            continue
        quality_rows.append({
            "table": table_name,
            "row_count": len(frame),
            "duplicate_rows": int(frame.duplicated().sum()),
            "columns_with_missing_values": int(frame.isna().any().sum()),
            "missing_cells": int(frame.isna().sum().sum()),
        })
    for col in ["driverId", "constructorId", "raceId", "grid", "positionOrder", "points"]:
        if col in enriched.columns:
            quality_rows.append({
                "table": f"enriched.{col}",
                "row_count": len(enriched),
                "duplicate_rows": 0,
                "columns_with_missing_values": int(enriched[col].isna().any()),
                "missing_cells": int(enriched[col].isna().sum()),
            })
    pd.DataFrame(quality_rows).to_csv(PROCESSED_DIR / "data_quality_report.csv", index=False)

    # Charts.
    if not races_per_year.empty:
        plt.figure(figsize=(12, 5))
        sns.lineplot(data=races_per_year, x="year", y="race_count")
        plt.title("Formula 1 Races per Year")
        plt.xlabel("Season")
        plt.ylabel("Number of races")
        save_plot(CHART_DIR / "races_per_year.png", ("races_per_season.png",))

    if "driver_name" in enriched.columns:
        wins_chart = enriched[enriched["positionOrder"].eq(1)].groupby("driver_name").size().nlargest(10).sort_values()
        if not wins_chart.empty:
            plt.figure(figsize=(10, 6))
            wins_chart.plot(kind="barh")
            plt.title("Top 10 Drivers by Race Wins")
            plt.xlabel("Wins")
            plt.ylabel("Driver")
            save_plot(CHART_DIR / "top_drivers_wins.png", ("top_drivers_by_wins.png",))

        podium_chart = enriched[enriched["positionOrder"].between(1, 3)].groupby("driver_name").size().nlargest(10).sort_values()
        if not podium_chart.empty:
            plt.figure(figsize=(10, 6))
            podium_chart.plot(kind="barh")
            plt.title("Top 10 Drivers by Podium Finishes")
            plt.xlabel("Podiums")
            plt.ylabel("Driver")
            save_plot(CHART_DIR / "top_drivers_podiums.png", ("top_drivers_by_podiums.png",))

    if "year" in enriched.columns and not dnf_by_year.empty:
        plt.figure(figsize=(12, 5))
        sns.lineplot(data=dnf_by_year, x="year", y="dnf_like_rate_pct")
        plt.title("DNF-like Status Rate by Season")
        plt.xlabel("Season")
        plt.ylabel("Entries not classified as finished (%)")
        save_plot(CHART_DIR / "dnf_rate_by_year.png", ("dnf_rate_by_season.png",))

    if not retirement_reasons.empty:
        top_reasons = retirement_reasons.head(12).iloc[::-1]
        plt.figure(figsize=(12, 7))
        plt.barh(top_reasons["status"].astype(str), top_reasons["count"])
        plt.title("Most Common Formula 1 Retirement Statuses")
        plt.xlabel("Entries")
        save_plot(CHART_DIR / "retirement_reasons.png")

    if "constructor_name" in enriched.columns:
        constructor_wins = (enriched[enriched["is_win"].eq(1)]
            .groupby("constructor_name").size().nlargest(15).sort_values())
        if not constructor_wins.empty:
            plt.figure(figsize=(12, 7))
            constructor_wins.plot(kind="barh")
            plt.title("Top 15 Constructors by Wins")
            plt.xlabel("Wins")
            save_plot(CHART_DIR / "top_constructors_by_wins.png")

    print("\nAnalysis complete.")
    print(f"Processed tables: {PROCESSED_DIR}")
    print(f"Charts: {CHART_DIR}")
    print("Review status_category labels before interpreting reliability causes.")


if __name__ == "__main__":
    main()
