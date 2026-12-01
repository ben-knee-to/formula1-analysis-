
from pathlib import Path
import re

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"

st.set_page_config(
    page_title="F1 2025 Prediction vs Reality",
    page_icon="🏁",
    layout="wide"
)

st.title("🏁 F1 2025 — Prediction vs Reality")
st.caption("Actual 2025 season vs pre-season ML forecasts")

TEAM_ALIASES = {
    "redbullracing": "redbull",
    "redbull": "redbull",
    "mclaren": "mclaren",
    "mercedes": "mercedes",
    "ferrari": "ferrari",
    "williams": "williams",
    "astonmartin": "astonmartin",
    "astonmartinaramco": "astonmartin",
    "haas": "haasf1team",
    "haasf1team": "haasf1team",
    "alpine": "alpinef1team",
    "alpinef1team": "alpinef1team",
    "kicksauber": "sauber",
    "sauber": "sauber",
    "racingbulls": "rbf1team",
    "rbf1team": "rbf1team",
    "rb": "rbf1team",
}


def clean_name(value):
    value = re.sub(r"[^a-z0-9]", "", str(value).lower())
    return value


def driver_key(value):
    value = clean_name(value)
    # Actual standings append a three-letter driver code.
    if len(value) > 3 and value[-3:] in {
        "nor", "ver", "pia", "rus", "lec", "ham",
        "ant", "alb", "sai", "had", "gas", "alo",
        "str", "hul", "oco", "bea", "law", "tsu",
        "bor", "col", "doo"
    }:
        value = value[:-3]
    return value


def team_key(value):
    value = clean_name(value)
    return TEAM_ALIASES.get(value, value)


@st.cache_data
def load_data():
    drivers = pd.read_csv(
        RAW / "f1_2025_drivers_standings.csv"
    )
    races = pd.read_csv(
        RAW / "f1_2025_race_results.csv"
    )
    teams = pd.read_csv(
        RAW / "f1_2025_teams_standings.csv"
    )
    driver_pred = pd.read_csv(
        REPORTS / "next_season_driver_predictions.csv"
    )
    team_pred = pd.read_csv(
        REPORTS / "next_season_constructor_predictions.csv"
    )

    return drivers, races, teams, driver_pred, team_pred


try:
    driver_standings, races, team_standings, dp, cp = load_data()
except (FileNotFoundError, pd.errors.EmptyDataError) as exc:
    st.error(f"Unable to load required CSV: {exc}")
    st.stop()

dp = dp[dp["prediction_year"] == 2025].copy()
cp = cp[cp["prediction_year"] == 2025].copy()

if dp.empty or cp.empty:
    st.error("No 2025 forecasts found in prediction reports.")
    st.stop()

# Standardise identifiers
driver_standings["key"] = driver_standings["driver"].map(driver_key)
team_standings["key"] = team_standings["team"].map(team_key)
races["driver_key"] = races["driver"].map(driver_key)
races["team_key"] = races["team"].map(team_key)

dp["key"] = dp["driver_name"].map(driver_key)
cp["key"] = cp["name"].map(team_key)

races["finish"] = pd.to_numeric(
    races["position"], errors="coerce"
)

races["win"] = races["finish"].eq(1).astype(int)
races["podium"] = races["finish"].between(1, 3).astype(int)

# Count race wins and podiums.
# Non-numeric finishes are excluded from average_finish.
driver_stats = races.groupby("driver_key", as_index=False).agg(
    wins=("win", "sum"),
    podiums=("podium", "sum"),
    average_finish=("finish", "mean"),
    races=("race", "nunique")
).rename(columns={"driver_key": "key"})

team_stats = races.groupby("team_key", as_index=False).agg(
    wins=("win", "sum"),
    podiums=("podium", "sum"),
    average_finish=("finish", "mean")
).rename(columns={"team_key": "key"})

# Actual championship standings are authoritative for points.
actual_drivers = driver_standings.merge(
    driver_stats, on="key", how="left"
)

actual_teams = team_standings.merge(
    team_stats, on="key", how="left"
)

drivers = dp.merge(
    actual_drivers,
    on="key",
    how="outer",
    indicator=True,
    suffixes=("_pred", "_actual")
)

constructors = cp.merge(
    actual_teams,
    on="key",
    how="outer",
    indicator=True,
    suffixes=("_pred", "_actual")
)


def calculate_scores(df, metric):
    rows = []
    for label, suffix in [
        ("Previous season", "previous_season_baseline"),
        ("Ridge", "ridge"),
        ("Random Forest", "random_forest"),
        ("Selected prediction", "selected_prediction"),
    ]:
        column = f"{metric}_{suffix}"
        if column not in df.columns or metric not in df.columns:
            continue

        valid = df[[column, metric]].copy()
        valid = valid.apply(
            pd.to_numeric, errors="coerce"
        ).dropna()

        if valid.empty:
            continue

        error = valid[column] - valid[metric]
        rows.append({
            "Model": label,
            "MAE": error.abs().mean(),
            "RMSE": np.sqrt((error ** 2).mean()),
            "Entities": len(valid),
        })

    return pd.DataFrame(rows)


entity = st.radio(
    "Analysis",
    ["Constructors", "Drivers"],
    horizontal=True
)

if entity == "Constructors":
    df = constructors
    name_col = "name"
    metrics = ["points", "wins", "podiums", "average_finish"]
else:
    df = drivers
    name_col = "driver_name"
    metrics = ["wins", "podiums", "average_finish"]

st.subheader(f"{entity} — 2025 Championship")

if entity == "Constructors":
    standings = team_standings.sort_values("position")
    display_name = "team"
else:
    standings = driver_standings.sort_values("position")
    display_name = "driver"

st.dataframe(
    standings[["position", display_name, "points"]],
    hide_index=True,
    use_container_width=True
)

fig = px.bar(
    standings.sort_values("points"),
    x="points",
    y=display_name,
    orientation="h",
    title=f"2025 {entity} Championship Points",
)
st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Machine Learning Prediction Comparison")

metric = st.selectbox(
    "Compare performance metric",
    metrics,
    format_func=lambda x: x.replace("_", " ").title()
)

model_options = {
    "Selected prediction": "selected_prediction",
    "Previous-season baseline": "previous_season_baseline",
    "Ridge Regression": "ridge",
    "Random Forest": "random_forest",
}

selected_model = st.selectbox(
    "Forecast model",
    list(model_options)
)
suffix = model_options[selected_model]
prediction_col = f"{metric}_{suffix}"

matched = df[df["_merge"] == "both"].copy()

st.metric("Matched forecast entities", len(matched))

unmatched = df[df["_merge"] != "both"]
if not unmatched.empty:
    with st.expander("Review unmatched entities"):
        st.dataframe(
            unmatched[[name_col, "_merge"]],
            hide_index=True
        )

if prediction_col not in matched.columns:
    st.warning(f"Missing forecast column: {prediction_col}")
    st.stop()

comparison = matched[
    [name_col, metric, prediction_col]
].copy()

comparison = comparison.rename(columns={
    name_col: "Name",
    metric: "Actual",
    prediction_col: "Predicted"
})

comparison["Actual"] = pd.to_numeric(
    comparison["Actual"], errors="coerce"
)
comparison["Predicted"] = pd.to_numeric(
    comparison["Predicted"], errors="coerce"
)

comparison = comparison.dropna()
comparison["Error"] = (
    comparison["Predicted"] - comparison["Actual"]
)
comparison["Absolute Error"] = comparison["Error"].abs()

tab1, tab2, tab3 = st.tabs([
    "Performance Charts",
    "Top 3 Comparison",
    "Model Evaluation"
])

with tab1:
    st.subheader("Actual vs Predicted")

    plot_df = comparison.melt(
        id_vars="Name",
        value_vars=["Actual", "Predicted"],
        var_name="Type",
        value_name="Value"
    )

    fig = px.bar(
        plot_df,
        x="Name",
        y="Value",
        color="Type",
        barmode="group",
        title=f"{entity}: {metric.title()} Comparison"
    )

    fig.update_layout(
        height=700,
        margin=dict(l=120, r=30, t=80, b=50),
        yaxis=dict(
            tickmode="array",
            tickvals=comparison["Name"].tolist(),
            ticktext=comparison["Name"].tolist(),
            tickfont=dict(size=9),
            automargin=True
        ),
        bargap=0.15,
        legend=dict(
            orientation="h",
            y=1.08,
            x=0
        )
    )

    st.plotly_chart(fig, width="stretch")

    #st.plotly_chart(fig, use_container_width=True)

    fig = px.scatter(
        comparison,
        x="Actual",
        y="Predicted",
        hover_name="Name",
        title="Prediction Accuracy Scatter Plot"
    )

    if not comparison.empty:
        low = min(
            comparison["Actual"].min(),
            comparison["Predicted"].min()
        )
        high = max(
            comparison["Actual"].max(),
            comparison["Predicted"].max()
        )
        fig.add_shape(
            type="line",
            x0=low, y0=low,
            x1=high, y1=high,
            line=dict(dash="dash")
        )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Largest Prediction Errors")
    error_chart = comparison.nlargest(
        10, "Absolute Error"
    )

    fig = px.bar(
        error_chart,
        x="Name",
        y="Error",
        title="Prediction Error (Predicted - Actual)"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        comparison.sort_values("Absolute Error", ascending=False),
        hide_index=True,
        use_container_width=True
    )

with tab2:
    st.subheader("Top Three: Predicted vs Actual")

    lower_is_better = metric == "average_finish"

    pred_top = comparison.sort_values(
        "Predicted", ascending=lower_is_better
    ).head(3)

    actual_top = comparison.sort_values(
        "Actual", ascending=lower_is_better
    ).head(3)

    left, right = st.columns(2)

    with left:
        st.markdown("**Predicted Top 3**")
        st.dataframe(
            pred_top[["Name", "Predicted"]],
            hide_index=True
        )

    with right:
        st.markdown("**Actual Top 3**")
        st.dataframe(
            actual_top[["Name", "Actual"]],
            hide_index=True
        )

    overlap = len(
        set(pred_top["Name"]) & set(actual_top["Name"])
    )
    st.metric("Top-three overlap", f"{overlap}/3")

    st.caption(
        "This ranking uses the selected performance metric. "
        "It is not necessarily the championship top three."
    )

with tab3:
    st.subheader("Which Model Was Most Accurate?")

    scores = calculate_scores(matched, metric)

    if scores.empty:
        st.warning("No valid predictions to evaluate.")
    else:
        st.dataframe(
            scores.sort_values("MAE"),
            hide_index=True,
            use_container_width=True
        )

        fig = px.bar(
            scores,
            x="Model",
            y="MAE",
            title="Mean Absolute Error by Model"
        )
        st.plotly_chart(fig, use_container_width=True)

        fig = px.bar(
            scores,
            x="Model",
            y="RMSE",
            title="Root Mean Squared Error by Model"
        )
        st.plotly_chart(fig, use_container_width=True)

st.divider()
st.caption(
    "2025 season comparison. Points come from the supplied "
    "championship standings; wins, podiums and average finish "
    "come from the supplied race-results CSV. "
    "Qualifying statistics are unavailable in these three files."
)
