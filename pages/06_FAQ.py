
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

st.set_page_config(
    page_title="F1 Business Insights & ML",
    page_icon="🏎️",
    layout="wide"
)

st.title("🏎️ Formula 1: Business Insights & Machine Learning")
st.caption(
    "10 analytical questions using historical race results, "
    "machine-learning evaluations and season forecasts."
)


@st.cache_data
def read_csv(path):
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def find_report(name):
    matches = list(REPORTS.rglob(name)) if REPORTS.exists() else []
    return read_csv(matches[0]) if matches else pd.DataFrame()


def numeric(df, columns):
    for c in columns:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def show_chart(fig):
    st.plotly_chart(fig, width="stretch")


def missing(message):
    st.warning(message)


def top_chart(df, name, value, title):
    df = df.sort_values(value, ascending=True)
    fig = px.bar(
        df, x=value, y=name,
        orientation="h", title=title,
        text_auto=True
    )
    fig.update_layout(
        height=max(450, len(df) * 35),
        margin=dict(l=150, r=30, t=60, b=40)
    )
    show_chart(fig)


df = read_csv(PROCESSED / "f1_results_enriched.csv")

if not df.empty:
    df = numeric(df, [
        "year", "raceId", "driverId", "constructorId",
        "grid", "positionOrder", "points",
        "is_win", "is_podium", "is_dnf_like",
        "positions_gained"
    ])

    if "driver_name" not in df and "driverId" in df:
        df["driver_name"] = df["driverId"].astype(str)

    if "constructor_name" not in df and "constructorId" in df:
        df["constructor_name"] = df["constructorId"].astype(str)

    if "is_win" not in df and "positionOrder" in df:
        df["is_win"] = (df["positionOrder"] == 1).astype(int)

    if "is_podium" not in df and "positionOrder" in df:
        df["is_podium"] = df["positionOrder"].between(1, 3).astype(int)

    if "positions_gained" not in df and {
        "grid", "positionOrder"
    }.issubset(df.columns):
        df["positions_gained"] = df["grid"] - df["positionOrder"]

    if "year" in df:
        years = sorted(df["year"].dropna().astype(int).unique())
        if years:
            start, end = st.sidebar.select_slider(
                "Historical year range",
                options=years,
                value=(years[0], years[-1])
            )
            df = df[df["year"].between(start, end)].copy()

questions = [
    "1. Which drivers have the most wins and podiums?",
    "2. Which constructors have been most successful?",
    "3. Does qualifying position influence race finishing position?",
    "4. Which drivers gain the most race positions?",
    "5. How frequent are retirements and what causes them?",
    "6. How does grid position affect podium probability?",
    "7. Which ML model predicts podium finishes best?",
    "8. Can historical performance predict the next season?",
    "9. How accurate were the 2025 forecasts?",
    "10. Does ML outperform the previous-season baseline?"
]

question = st.selectbox("Select an analytical question", questions)

st.divider()

if question.startswith("1."):
    st.subheader("Historical Driver Wins and Podiums")

    if df.empty or not {
        "driver_name", "is_win", "is_podium"
    }.issubset(df.columns):
        missing("Historical driver results are unavailable.")
    else:
        result = df.groupby("driver_name").agg(
            Wins=("is_win", "sum"),
            Podiums=("is_podium", "sum"),
            Entries=("raceId", "nunique")
        ).reset_index()

        result = result.sort_values("Wins", ascending=False).head(10)

        st.metric("Leading Driver Wins", f"{result['Wins'].max():,.0f}")

        plot = result.melt(
            id_vars="driver_name",
            value_vars=["Wins", "Podiums"],
            var_name="Metric",
            value_name="Count"
        )

        show_chart(px.bar(
            plot, x="driver_name", y="Count",
            color="Metric", barmode="group",
            title="Top 10 Drivers: Wins and Podiums"
        ))
        st.dataframe(result, hide_index=True, width="stretch")
        st.info(
            "Interpretation: Total wins and podiums measure historical "
            "success, but drivers competed across different eras "
            "and numbers of races."
        )

elif question.startswith("2."):
    st.subheader("Constructor Performance")

    if df.empty or not {
        "constructor_name", "is_win", "points"
    }.issubset(df.columns):
        missing("Constructor performance data is unavailable.")
    else:
        result = df.groupby("constructor_name").agg(
            Wins=("is_win", "sum"),
            Points=("points", "sum"),
            Entries=("raceId", "nunique")
        ).reset_index()

        metric = st.radio(
            "Compare constructors by",
            ["Wins", "Points"],
            horizontal=True
        )
        top = result.nlargest(10, metric)
        top_chart(top, "constructor_name", metric,
                  f"Top 10 Constructors by {metric}")
        st.dataframe(top, hide_index=True, width="stretch")
        st.info(
            "Championship points systems changed over time. "
            "Historical points totals are not directly comparable "
            "across every Formula 1 era."
        )

elif question.startswith("3."):
    st.subheader("Qualifying vs Finishing Position")

    if df.empty or not {
        "grid", "positionOrder"
    }.issubset(df.columns):
        missing("Grid and finishing positions are unavailable.")
    else:
        valid = df[
            (df["grid"] > 0) & (df["positionOrder"] > 0)
        ].dropna(subset=["grid", "positionOrder"])

        if valid.empty:
            missing("No valid qualifying and finishing pairs.")
        else:
            corr = valid["grid"].corr(valid["positionOrder"])
            st.metric("Pearson Correlation", f"{corr:.3f}")

            plot = valid.sample(
                n=min(5000, len(valid)), random_state=42
            )
            show_chart(px.scatter(
                plot, x="grid", y="positionOrder",
                opacity=0.3,
                title="Starting Grid vs Official Finishing Order"
            ))
            st.info(
                "A positive correlation means drivers starting "
                "further back tend to finish further back. "
                "Correlation does not establish causation."
            )

elif question.startswith("4."):
    st.subheader("Drivers Who Gain Race Positions")

    if df.empty or not {
        "driver_name", "positions_gained", "grid"
    }.issubset(df.columns):
        missing("Position-gain data is unavailable.")
    else:
        valid = df[df["grid"] > 0].copy()
        result = valid.groupby("driver_name").agg(
            Average_Gain=("positions_gained", "mean"),
            Entries=("positions_gained", "count")
        ).reset_index()

        minimum = st.slider("Minimum race entries", 5, 100, 20)
        result = result[result["Entries"] >= minimum]
        top = result.nlargest(10, "Average_Gain")

        if top.empty:
            missing("No drivers meet the minimum-entry requirement.")
        else:
            top_chart(
                top, "driver_name", "Average_Gain",
                "Highest Average Positions Gained"
            )
            st.dataframe(top, hide_index=True, width="stretch")
            st.info(
                "Position gains are calculated from grid minus "
                "official finishing order. Retirements and "
                "non-standard classifications can affect results."
            )

elif question.startswith("5."):
    st.subheader("Retirement and Reliability Analysis")

    if df.empty or "is_dnf_like" not in df:
        missing("Retirement classifications are unavailable.")
    else:
        rate = df["is_dnf_like"].mean() * 100
        st.metric("DNF-like Outcome Rate", f"{rate:.2f}%")

        if "year" in df:
            trend = df.groupby("year")["is_dnf_like"].mean().mul(100)
            show_chart(px.line(
                x=trend.index, y=trend.values,
                labels={"x": "Season", "y": "DNF-like Rate (%)"},
                title="Historical Retirement Trend"
            ))

        category = next(
            (c for c in ["status_category", "dnf_category",
                         "reliability_category", "status_group"]
             if c in df.columns),
            None
        )

        if category:
            causes = df[df["is_dnf_like"] == 1][category]
            counts = causes.value_counts().reset_index()
            counts.columns = ["Cause", "Count"]
            show_chart(px.bar(
                counts, x="Cause", y="Count",
                title="Retirement Categories"
            ))
        else:
            st.info(
                "The processed data does not expose a recognised "
                "retirement-cause column. Cause-level results "
                "cannot be calculated from this file."
            )

        st.caption(
            "DNF-like is the project's existing status-based "
            "classification, not necessarily a mechanical failure."
        )

elif question.startswith("6."):
    st.subheader("Grid Position and Podium Probability")

    if df.empty or not {
        "grid", "is_podium"
    }.issubset(df.columns):
        missing("Grid and podium data is unavailable.")
    else:
        valid = df[df["grid"].between(1, 30)]
        result = valid.groupby("grid").agg(
            Podium_Rate=("is_podium", "mean"),
            Entries=("is_podium", "count")
        ).reset_index()
        result["Podium_Rate"] *= 100

        show_chart(px.bar(
            result, x="grid", y="Podium_Rate",
            title="Observed Podium Rate by Starting Position",
            labels={
                "grid": "Starting Grid Position",
                "Podium_Rate": "Podium Rate (%)"
            }
        ))
        st.dataframe(result, hide_index=True, width="stretch")
        st.info(
            "These are historical observed podium rates, "
            "not probabilities produced by the trained ML model."
        )

elif question.startswith("7."):
    st.subheader("Podium Classification Model Comparison")
    report = find_report("podium_model_comparison.csv")

    if report.empty:
        missing("Missing reports/podium_model_comparison.csv")
    else:
        st.dataframe(report, hide_index=True, width="stretch")
        st.caption(
            "Compare accuracy and ROC-AUC only when models "
            "were evaluated on the same holdout data."
        )

elif question.startswith("8."):
    st.subheader("Next-Season Forecasting")

    choice = st.radio(
        "Forecast entity",
        ["Drivers", "Constructors"],
        horizontal=True
    )
    filename = (
        "next_season_driver_predictions.csv"
        if choice == "Drivers"
        else "next_season_constructor_predictions.csv"
    )
    report = find_report(filename)

    if report.empty:
        missing(f"Missing reports/{filename}")
    else:
        name = "driver_name" if choice == "Drivers" else "name"
        if name not in report:
            missing(f"Expected name column '{name}' was not found.")
        else:
            available = [
                c for c in report.columns
                if c.endswith("_selected_prediction")
            ]
            if available:
                target = st.selectbox("Forecast metric", available)
                top = report.nlargest(10, target)
                top_chart(top, name, target, "Top Forecasts")
                st.dataframe(top, hide_index=True, width="stretch")
            else:
                st.dataframe(report, hide_index=True, width="stretch")

            st.info(
                "These are stored next-season forecasts. "
                "They are not automatically updated predictions."
            )

elif question.startswith("9."):
    st.subheader("2025 Prediction Accuracy")

    choice = st.radio(
        "Evaluate",
        ["Drivers", "Constructors"],
        horizontal=True
    )
    forecast_name = (
        "next_season_driver_predictions.csv"
        if choice == "Drivers"
        else "next_season_constructor_predictions.csv"
    )
    forecast = find_report(forecast_name)

    actual_name = (
        "f1_2025_drivers_standings.csv"
        if choice == "Drivers"
        else "f1_2025_teams_standings.csv"
    )
    actual = read_csv(ROOT / "data" / "raw" / actual_name)

    if forecast.empty or actual.empty:
        missing(
            "2025 forecast or actual standings file is missing. "
            "The existing Prediction vs Reality page can still "
            "be used for the full comparison."
        )
    else:
        st.write("2025 Forecast Records", len(forecast))
        st.write("2025 Actual Standing Records", len(actual))

        st.info(
            "The complete 2025 comparison requires the same "
            "driver/team name mapping and metric definitions "
            "used in your working Prediction vs Reality page. "
            "This section does not calculate MAE from "
            "unverified matches."
        )
        with st.expander("Forecast data"):
            st.dataframe(forecast, width="stretch")
        with st.expander("Actual standings"):
            st.dataframe(actual, width="stretch")

elif question.startswith("10."):
    st.subheader("Machine Learning vs Historical Baseline")

    choice = st.radio(
        "Compare",
        ["Drivers", "Constructors"],
        horizontal=True
    )
    filename = (
        "driver_model_comparison.csv"
        if choice == "Drivers"
        else "constructor_model_comparison.csv"
    )
    report = find_report(filename)

    if report.empty:
        missing(f"Missing reports/{filename}")
    else:
        st.dataframe(report, hide_index=True, width="stretch")

        columns = {c.lower(): c for c in report.columns}
        model_col = next(
            (columns[c] for c in ["model", "model_name"]
             if c in columns), None
        )
        mae_col = next(
            (columns[c] for c in ["mae", "test_mae", "mean_mae"]
             if c in columns), None
        )

        if model_col and mae_col:
            chart_data = report.copy()
            chart_data[mae_col] = pd.to_numeric(
                chart_data[mae_col], errors="coerce"
            )
            chart_data = chart_data.dropna(subset=[mae_col])
            if not chart_data.empty:
                show_chart(px.bar(
                    chart_data, x=model_col, y=mae_col,
                    title="Model Comparison: MAE (Lower is Better)"
                ))
        else:
            st.info(
                "The report's metric layout differs from the "
                "standard model/MAE format. Raw evaluation "
                "results are displayed above."
            )

st.divider()
st.caption(
    "Source: Formula 1 historical data and saved project reports. "
    "Results depend on available files, selected seasons, "
    "data coverage and model evaluation definitions."
)
