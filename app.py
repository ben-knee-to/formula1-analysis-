
from pathlib import Path
import re

import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Formula 1 Historical EDA",
    page_icon="🏁",
    layout="wide",
)

st.title("🏁 Formula 1 — Historical EDA")
st.caption(
    "Race results, championships, qualifying performance and reliability"
)

# Search the project for original CSVs, without searching .venv
IGNORED_DIRS = {
    ".venv", "venv", "__pycache__", ".git", "site-packages"
}


@st.cache_data
def find_csv_files(root_string):
    root = Path(root_string)
    found = {}

    for path in root.rglob("*.csv"):
        if any(part in IGNORED_DIRS for part in path.parts):
            continue

        key = path.stem.lower()

        # Prefer files under data/raw if duplicate names exist
        priority = (
            0 if "data" in path.parts and "raw" in path.parts else 1
        )

        if key not in found or priority < found[key][0]:
            found[key] = (priority, path)

    return {
        name: item[1]
        for name, item in found.items()
    }


@st.cache_data
def read_csv(path_string):
    return pd.read_csv(
        path_string,
        na_values=["\\N"],
        low_memory=False,
    )


FILES = find_csv_files(str(ROOT))


def load_table(*possible_names):
    for name in possible_names:
        path = FILES.get(name.lower())
        if path is not None:
            try:
                return read_csv(str(path))
            except Exception as exc:
                st.warning(f"Could not read {path.name}: {exc}")
    return pd.DataFrame()


def column(df, *names):
    """Return the first matching column, ignoring case."""
    lookup = {str(c).lower(): c for c in df.columns}

    for name in names:
        if name.lower() in lookup:
            return lookup[name.lower()]

    return None


def numeric(df, col):
    if col is not None:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def chart_bar(df, label_col, value_col, title, x_title=None,
              ascending=False, height=430):
    if df.empty or label_col not in df or value_col not in df:
        st.info(f"No usable data available for: {title}")
        return

    plot = df[[label_col, value_col]].dropna().copy()
    plot = plot.sort_values(value_col, ascending=ascending)

    fig = px.bar(
        plot,
        x=value_col,
        y=label_col,
        orientation="h",
        title=title,
        text=value_col,
        labels={
            label_col: "",
            value_col: x_title or value_col,
        },
    )
    fig.update_layout(
        height=height,
        yaxis={"categoryorder": "total ascending"},
        showlegend=False,
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    st.plotly_chart(fig, use_container_width=True)


def top_counts(df, group_col, label_col, value_name, top_n=10):
    if df.empty:
        return pd.DataFrame()

    out = (
        df.groupby(group_col, dropna=True)
        .size()
        .reset_index(name=value_name)
        .sort_values(value_name, ascending=False)
        .head(top_n)
    )
    return out.rename(columns={group_col: label_col})


# ============================================================
# LOAD ORIGINAL TABLES
# ============================================================

results = load_table("results")
races = load_table("races", "race")
drivers = load_table("drivers", "driver")
constructors = load_table("constructors", "constructor")
qualifying = load_table("qualifying")
driver_standings = load_table("driver_standings", "driver_standing")
constructor_standings = load_table(
    "constructor_standings",
    "constructor_standing",
)
status_table = load_table("status", "statuses")


# ============================================================
# VALIDATE AND PREPARE DATA
# ============================================================

required = {
    "results.csv": (results, ["raceId", "driverId", "constructorId"]),
    "races.csv": (races, ["raceId", "year"]),
    "drivers.csv": (drivers, ["driverId"]),
    "constructors.csv": (constructors, ["constructorId", "name"]),
}

missing = []
for filename, (df, cols) in required.items():
    if df.empty or any(column(df, c) is None for c in cols):
        missing.append(filename)

if missing:
    st.error(
        "Some required original CSVs could not be located or are missing "
        "required columns: " + ", ".join(missing)
    )
    st.write("CSV files detected by the dashboard:")
    st.write({
        name: str(path.relative_to(ROOT))
        for name, path in FILES.items()
    })
    st.stop()


# Normalize the key columns and join race, driver, constructor and status data.
race_id = column(results, "raceId")
driver_id = column(results, "driverId")
constructor_id = column(results, "constructorId")
position_col = column(results, "positionOrder")
grid_col = column(results, "grid")
status_id = column(results, "statusId")

race_year_id = column(races, "raceId")
year_col = column(races, "year")
race_round_col = column(races, "round")

driver_key = column(drivers, "driverId")
forename_col = column(drivers, "forename")
surname_col = column(drivers, "surname")

constructor_key = column(constructors, "constructorId")
constructor_name_col = column(constructors, "name")

if position_col is None or grid_col is None:
    st.error("results.csv must contain positionOrder and grid columns.")
    st.stop()

results[position_col] = pd.to_numeric(results[position_col], errors="coerce")
results[grid_col] = pd.to_numeric(results[grid_col], errors="coerce")

race_lookup = races[
    [race_year_id, year_col]
    + ([race_round_col] if race_round_col else [])
].drop_duplicates(race_year_id).copy()

race_lookup = race_lookup.rename(
    columns={race_year_id: race_id, year_col: "season"}
)

data = results.merge(race_lookup, on=race_id, how="left")

driver_lookup = drivers[[driver_key]].copy()
if forename_col:
    driver_lookup["forename"] = drivers[forename_col].fillna("")
else:
    driver_lookup["forename"] = ""
if surname_col:
    driver_lookup["surname"] = drivers[surname_col].fillna("")
else:
    driver_lookup["surname"] = ""

driver_lookup["driver_name"] = (
    driver_lookup["forename"].astype(str).str.strip()
    + " "
    + driver_lookup["surname"].astype(str).str.strip()
).str.strip()

data = data.merge(
    driver_lookup[[driver_key, "driver_name"]].drop_duplicates(driver_key),
    left_on=driver_id,
    right_on=driver_key,
    how="left",
)

constructor_lookup = constructors[
    [constructor_key, constructor_name_col]
].drop_duplicates(constructor_key).rename(
    columns={
        constructor_key: "constructor_key",
        constructor_name_col: "constructor_name",
    }
)

data = data.merge(
    constructor_lookup,
    left_on=constructor_id,
    right_on="constructor_key",
    how="left",
)

if status_id and not status_table.empty:
    status_key = column(status_table, "statusId")
    status_name = column(status_table, "status")
    if status_key and status_name:
        status_lookup = status_table[[status_key, status_name]].rename(
            columns={status_key: status_id, status_name: "status"}
        )
        data = data.merge(
            status_lookup.drop_duplicates(status_id),
            on=status_id,
            how="left",
        )

if "status" not in data.columns:
    data["status"] = "Unknown"

data["season"] = pd.to_numeric(data["season"], errors="coerce")
data = data.dropna(subset=["season"]).copy()
data["season"] = data["season"].astype(int)

# Use a real finishing position where available.
data["finish_position"] = pd.to_numeric(
    data[position_col], errors="coerce"
)
data["grid_position"] = pd.to_numeric(
    data[grid_col], errors="coerce"
)

# Results marked Finished or +N Lap(s) are classified finishers.
status_text = data["status"].fillna("").astype(str).str.strip()
finished = (
    status_text.str.fullmatch(r"Finished", case=False)
    | status_text.str.match(r"^\+\s*\d+\s*Lap", case=False)
)

# Exclude non-starters and qualification failures from DNF counts.
non_starter = status_text.str.contains(
    r"Did not start|DNS|Did not qualify|DNQ|"
    r"Did not prequalify|Withdrawn|Excluded|Disqualified",
    case=False,
    regex=True,
)

data["is_dnf"] = (~finished) & (~non_starter)

# For grid averages, grid=0 usually represents an unclassified/pit-lane
# starting position rather than an ordinary numerical grid position.
valid_grid = data[data["grid_position"] > 0].copy()

# Numeric result positions used throughout the dashboard.
data["is_win"] = data["finish_position"] == 1
data["is_podium"] = data["finish_position"].between(1, 3)


# ============================================================
# CHAMPIONSHIP WINNERS — FINAL STANDINGS OF EACH SEASON
# ============================================================

def season_champions(standings, races_df, entity_key):
    if standings.empty:
        return pd.DataFrame(columns=["season", entity_key])

    s_race = column(standings, "raceId")
    s_entity = column(standings, entity_key)
    s_position = column(standings, "position")

    r_id = column(races_df, "raceId")
    r_year = column(races_df, "year")
    r_round = column(races_df, "round")

    if not all([s_race, s_entity, s_position, r_id, r_year]):
        return pd.DataFrame(columns=["season", entity_key])

    race_cols = [r_id, r_year] + ([r_round] if r_round else [])
    race_info = races_df[race_cols].drop_duplicates(r_id).copy()

    if r_round:
        final_race = (
            race_info.sort_values([r_year, r_round])
            .groupby(r_year, as_index=False)
            .tail(1)
        )
    else:
        final_race = (
            race_info.sort_values(r_year)
            .groupby(r_year, as_index=False)
            .tail(1)
        )

    final_race = final_race.rename(
        columns={r_id: s_race, r_year: "season"}
    )

    joined = standings.merge(
        final_race[[s_race, "season"]],
        on=s_race,
        how="inner",
    )

    joined[s_position] = pd.to_numeric(joined[s_position], errors="coerce")
    champions = joined[joined[s_position] == 1][["season", s_entity]].copy()
    champions["season"] = pd.to_numeric(
        champions["season"], errors="coerce"
    )
    champions = champions.dropna(subset=["season"])
    champions["season"] = champions["season"].astype(int)

    return champions.rename(columns={s_entity: entity_key}).drop_duplicates()


driver_champions = season_champions(
    driver_standings, races, "driverId"
)
constructor_champions = season_champions(
    constructor_standings, races, "constructorId"
)

if not driver_champions.empty:
    driver_champions = driver_champions.merge(
        driver_lookup[[driver_key, "driver_name"]].drop_duplicates(driver_key),
        left_on="driverId",
        right_on=driver_key,
        how="left",
    )

if not constructor_champions.empty:
    constructor_champions = constructor_champions.merge(
        constructor_lookup,
        left_on="constructorId",
        right_on="constructor_key",
        how="left",
    )


# ============================================================
# SIDEBAR FILTERS
# ============================================================

min_year = int(data["season"].min())
max_year = int(data["season"].max())

st.sidebar.header("EDA filters")
selected_years = st.sidebar.slider(
    "Season range",
    min_value=min_year,
    max_value=max_year,
    value=(min_year, max_year),
)

filtered = data[
    data["season"].between(selected_years[0], selected_years[1])
].copy()

st.caption(
    f"Showing seasons {selected_years[0]}–{selected_years[1]}. "
    f"Source data detected through {max_year}."
)


# ============================================================
# DASHBOARD SECTIONS
# ============================================================

tabs = st.tabs([
    "Driver achievements",
    "Constructor achievements",
    "Qualifying & finishes",
    "Race participation",
    "Reliability & retirements",
])


# ------------------------------------------------------------
# 1. DRIVER ACHIEVEMENTS
# ------------------------------------------------------------
with tabs[0]:
    st.header("Driver achievements")

    c1, c2 = st.columns(2)

    with c1:
        wins = top_counts(
            filtered[filtered["is_win"]],
            "driver_name", "Driver", "Race wins"
        )
        chart_bar(wins, "Driver", "Race wins", "Top drivers by race wins")

    with c2:
        podiums = top_counts(
            filtered[filtered["is_podium"]],
            "driver_name", "Driver", "Podium finishes"
        )
        chart_bar(
            podiums, "Driver", "Podium finishes",
            "Top drivers by podium finishes"
        )

    st.divider()
    st.subheader("Most World Drivers' Championship titles")

    if driver_champions.empty:
        st.info(
            "Driver championship standings are unavailable. "
            "Check driver_standings.csv and its columns."
        )
    else:
        champ_counts = top_counts(
            driver_champions,
            "driver_name", "Driver", "Championship titles"
        )
        chart_bar(
            champ_counts, "Driver", "Championship titles",
            "Drivers with the most World Championship titles"
        )

    st.divider()
    st.subheader("Most pole positions")

    if not qualifying.empty:
        q_driver = column(qualifying, "driverId")
        q_position = column(qualifying, "position")
        q_race = column(qualifying, "raceId")

        if q_driver and q_position:
            q = qualifying.copy()
            q[q_position] = pd.to_numeric(q[q_position], errors="coerce")
            if q_race:
                q = q[q[q_race].isin(filtered[race_id].unique())]
            poles = q[q[q_position] == 1].merge(
                driver_lookup[[driver_key, "driver_name"]].drop_duplicates(driver_key),
                left_on=q_driver,
                right_on=driver_key,
                how="left",
            )
            pole_counts = top_counts(
                poles, "driver_name", "Driver", "Pole positions"
            )
            chart_bar(
                pole_counts, "Driver", "Pole positions",
                "Drivers with the most qualifying pole positions"
            )
        else:
            st.info("qualifying.csv needs driverId and position columns.")
    else:
        st.info(
            "qualifying.csv was not found. The grid position in results.csv "
            "is not a perfect substitute for qualifying pole position."
        )

    st.divider()
    st.subheader("Drivers with the most Grand Prix starts")

    starts = top_counts(
        filtered,
        "driver_name", "Driver", "Race entries"
    )

    # Count unique races rather than raw rows.
    starts = (
        filtered.groupby("driver_name")[race_id]
        .nunique()
        .reset_index(name="Grand Prix starts")
        .sort_values("Grand Prix starts", ascending=False)
        .head(10)
    )
    chart_bar(
        starts, "driver_name", "Grand Prix starts",
        "Drivers with the most race starts",
        x_title="Distinct races entered",
    )


# ------------------------------------------------------------
# 2. CONSTRUCTOR ACHIEVEMENTS
# ------------------------------------------------------------
with tabs[1]:
    st.header("Constructor achievements")

    c1, c2 = st.columns(2)

    with c1:
        constructor_wins = top_counts(
            filtered[filtered["is_win"]],
            "constructor_name", "Constructor", "Race wins"
        )
        chart_bar(
            constructor_wins, "Constructor", "Race wins",
            "Constructors with the most race wins"
        )

    with c2:
        if constructor_champions.empty:
            st.info(
                "Constructor championship standings are unavailable. "
                "Check constructor_standings.csv."
            )
        else:
            title_counts = top_counts(
                constructor_champions,
                "constructor_name", "Constructor", "Championship titles"
            )
            chart_bar(
                title_counts, "Constructor", "Championship titles",
                "Constructors with the most Constructors' Championship titles"
            )

    st.divider()
    st.subheader("Constructors associated with World Drivers' Champions")

    if not driver_champions.empty:
        champion_seasons = driver_champions[["season", "driverId"]].drop_duplicates()
        champion_entries = filtered.merge(
            champion_seasons,
            left_on=[ "season", driver_id ],
            right_on=["season", "driverId"],
            how="inner",
        )

        # Count distinct champion drivers per constructor, not titles or wins.
        champion_driver_counts = (
            champion_entries[
                ["constructor_name", "driver_name"]
            ].dropna().drop_duplicates()
            .groupby("constructor_name")["driver_name"]
            .nunique()
            .reset_index(name="Distinct champion drivers")
            .sort_values("Distinct champion drivers", ascending=False)
            .head(10)
        )

        chart_bar(
            champion_driver_counts,
            "constructor_name",
            "Distinct champion drivers",
            "Constructors that raced with the most different Drivers' Champions",
            x_title="Distinct drivers who won a title while racing for the constructor",
        )
        st.caption(
            "This counts distinct drivers who won a Drivers' Championship "
            "in a season when they recorded a result for that constructor."
        )
    else:
        st.info("Driver championship data is required for this chart.")

    st.divider()
    st.subheader("Best constructor finishing positions")

    finish_data = filtered.dropna(
        subset=["constructor_name", "finish_position"]
    )
    constructor_finish = (
        finish_data.groupby("constructor_name")
        .agg(
            Average_finish=("finish_position", "mean"),
            Best_finish=("finish_position", "min"),
            Race_entries=(race_id, "count"),
        )
        .reset_index()
    )

    # Filter out very small samples for a more meaningful average.
    constructor_finish = constructor_finish[
        constructor_finish["Race_entries"] >= 20
    ]

    chart_bar(
        constructor_finish.nsmallest(10, "Average_finish"),
        "constructor_name", "Average_finish",
        "Best average finishing position by constructor (minimum 20 entries)",
        x_title="Average finishing position — lower is better",
        ascending=True,
    )

    st.dataframe(
        constructor_finish.sort_values("Average_finish").head(20),
        use_container_width=True,
    )


# ------------------------------------------------------------
# 3. QUALIFYING & FINISHES
# ------------------------------------------------------------
with tabs[2]:
    st.header("Starting positions and finishing performance")

    st.subheader("Drivers with the best average starting positions")

    driver_grid = (
        valid_grid.groupby("driver_name")
        .agg(
            Average_grid=("grid_position", "mean"),
            Starts=(race_id, "nunique"),
        )
        .reset_index()
    )
    driver_grid = driver_grid[driver_grid["Starts"] >= 20]

    chart_bar(
        driver_grid.nsmallest(10, "Average_grid"),
        "driver_name", "Average_grid",
        "Drivers with the best average starting positions (minimum 20 starts)",
        x_title="Average grid position — lower is better",
        ascending=True,
    )

    st.divider()
    st.subheader("Constructors with the best average starting positions")

    constructor_grid = (
        valid_grid.groupby("constructor_name")
        .agg(
            Average_grid=("grid_position", "mean"),
            Starts=(race_id, "count"),
        )
        .reset_index()
    )
    constructor_grid = constructor_grid[constructor_grid["Starts"] >= 20]

    chart_bar(
        constructor_grid.nsmallest(10, "Average_grid"),
        "constructor_name", "Average_grid",
        "Constructors with the best average grid position (minimum 20 entries)",
        x_title="Average grid position — lower is better",
        ascending=True,
    )

    st.divider()
    st.subheader("Best race finish by constructor")

    best_finish = (
        filtered.dropna(subset=["finish_position"])
        .groupby("constructor_name")
        .agg(
            Best_finish=("finish_position", "min"),
            Race_entries=(race_id, "count"),
        )
        .reset_index()
    )
    best_finish = best_finish[best_finish["Race_entries"] >= 20]

    chart_bar(
        best_finish.nsmallest(10, "Best_finish"),
        "constructor_name", "Best_finish",
        "Best single-race finishing position by constructor",
        x_title="Best finishing position — 1 is first",
        ascending=True,
    )


# ------------------------------------------------------------
# 4. RACE PARTICIPATION
# ------------------------------------------------------------
with tabs[3]:
    st.header("Race participation over time")

    races_per_season = (
        filtered.groupby("season")[race_id]
        .nunique()
        .reset_index(name="Number of races")
    )

    fig = px.line(
        races_per_season,
        x="season",
        y="Number of races",
        markers=True,
        title="Number of Grand Prix races per season",
        labels={"season": "Season", "Number of races": "Number of races"},
    )
    st.plotly_chart(fig, use_container_width=True)

    drivers_per_season = (
        filtered.groupby("season")["driver_name"]
        .nunique()
        .reset_index(name="Unique drivers")
    )
    fig = px.line(
        drivers_per_season,
        x="season",
        y="Unique drivers",
        markers=True,
        title="Number of unique drivers participating per season",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "These charts count distinct race IDs and drivers. They do not "
        "measure the number of wins in each season."
    )


# ------------------------------------------------------------
# 5. RELIABILITY & RETIREMENTS
# ------------------------------------------------------------
with tabs[4]:
    st.header("Reliability and retirements")

    st.subheader("DNF rate per season")

    dnf_by_season = (
        filtered.groupby("season")
        .agg(
            Race_entries=(race_id, "size"),
            DNFs=("is_dnf", "sum"),
        )
        .reset_index()
    )
    dnf_by_season["DNF rate (%)"] = (
        100 * dnf_by_season["DNFs"] / dnf_by_season["Race_entries"]
    )

    fig = px.line(
        dnf_by_season,
        x="season",
        y="DNF rate (%)",
        markers=True,
        title="DNF rate by season",
        hover_data=["Race_entries", "DNFs"],
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "DNF classification: result statuses other than Finished or +N Lap(s), "
        "excluding disqualifications and non-start/qualification statuses. "
        "This is a dataset-based definition and may need refinement for older eras."
    )

    st.divider()
    st.subheader("Constructors with the most DNFs")

    dnf_rows = filtered[filtered["is_dnf"]].copy()

    constructor_dnf = (
        dnf_rows.groupby("constructor_name")
        .size()
        .reset_index(name="DNFs")
        .sort_values("DNFs", ascending=False)
        .head(10)
    )

    chart_bar(
        constructor_dnf,
        "constructor_name",
        "DNFs",
        "Constructors with the most recorded DNFs",
    )

    st.divider()
    st.subheader("Most common retirement / non-finish reasons")

    retirement_reasons = (
        dnf_rows["status"].fillna("Unknown")
        .value_counts()
        .head(15)
        .rename_axis("Retirement reason")
        .reset_index(name="Occurrences")
    )

    chart_bar(
        retirement_reasons,
        "Retirement reason",
        "Occurrences",
        "Most common recorded DNF statuses",
        height=520,
    )

    st.divider()
    st.subheader("Inspect the underlying DNF records")

    st.dataframe(
        dnf_rows[
            [
                "season",
                "driver_name",
                "constructor_name",
                "status",
            ]
        ].sort_values(["season", "constructor_name"]),
        use_container_width=True,
    )


# ============================================================
# DATA SOURCES / VALIDATION
# ============================================================

with st.expander("Data files detected"):
    for name, path in sorted(FILES.items()):
        st.write(f"**{name}.csv** — `{path.relative_to(ROOT)}`")

with st.expander("Calculation notes"):
    st.markdown(
        """
        - **Race wins:** result rows with `positionOrder == 1`.
        - **Podiums:** result rows with finishing positions 1–3.
        - **Championships:** position 1 in the standings at the final round of each season.
        - **Pole positions:** qualifying position 1 when `qualifying.csv` is available.
        - **Average grid:** excludes grid position 0 and requires at least 20 starts/entries.
        - **DNFs:** classified using the result `status` text; the exact definition matters.
        - **Races per season:** counts unique `raceId` values, not wins.
        """
    )
