
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

st.set_page_config(
    page_title="F1 Predictions",
    page_icon="🏆",
    layout="wide",
)

st.title("🏆 Formula 1 Prediction Dashboard")
st.caption("Existing machine-learning forecasts and model evaluation")


@st.cache_data
def load_report(filename):
    path = REPORTS / filename
    if not path.exists():
        return None
    return pd.read_csv(path)


def prediction_chart(df, entity, metric, model):
    suffixes = {
        "Selected model": "selected_prediction",
        "Previous season": "previous_season_baseline",
        "Ridge": "ridge",
        "Random Forest": "random_forest",
    }

    column = f"{metric}_{suffixes[model]}"
    name_col = "driver_name" if entity == "Driver" else "name"

    if column not in df.columns:
        st.warning(f"Prediction column unavailable: {column}")
        return

    plot_df = df[[name_col, column]].copy()
    plot_df[column] = pd.to_numeric(
        plot_df[column], errors="coerce"
    )
    plot_df = plot_df.dropna()

    # A higher score is better for counts and points.
    # A lower score is better for finishing/grid positions.
    lower_is_better = metric in ["average_finish", "average_grid"]

    plot_df = plot_df.sort_values(
        column, ascending=lower_is_better
    ).head(10)

    top3 = plot_df.head(3)

    st.subheader("Predicted Top 3")
    cols = st.columns(3)

    for i, (_, row) in enumerate(top3.iterrows()):
        with cols[i]:
            st.metric(
                f"P{i + 1}: {row[name_col]}",
                f"{row[column]:.2f}",
            )

    fig = px.bar(
        plot_df.sort_values(column),
        x=column,
        y=name_col,
        orientation="h",
        title=f"{entity} forecast: {metric.replace('_', ' ').title()}",
        labels={
            column: metric.replace("_", " ").title(),
            name_col: entity,
        },
    )

    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        plot_df.reset_index(drop=True),
        hide_index=True,
        use_container_width=True,
    )


tab1, tab2, tab3 = st.tabs([
    "Season Forecasts",
    "Race Podium Model",
    "Backtesting & Evaluation",
])

with tab1:
    entity = st.radio(
        "Prediction category",
        ["Driver", "Constructor"],
        horizontal=True,
    )

    filename = (
        "next_season_driver_predictions.csv"
        if entity == "Driver"
        else "next_season_constructor_predictions.csv"
    )

    df = load_report(filename)

    if df is None:
        st.error(f"Missing report: {filename}")
    else:
        years = sorted(df["prediction_year"].dropna().unique())
        year = st.selectbox("Forecast season", years)
        df = df[df["prediction_year"] == year]

        metrics = [
            "podiums",
            "pole_starts",
            "wins",
            "average_finish",
            "average_grid",
        ]

        if entity == "Constructor":
            metrics.insert(0, "points")

        metric = st.selectbox(
            "Performance metric",
            metrics,
            format_func=lambda x: x.replace("_", " ").title(),
        )

        model = st.selectbox(
            "Forecast approach",
            [
                "Selected model",
                "Previous season",
                "Ridge",
                "Random Forest",
            ],
        )

        st.info(
            "Forecast rankings are based on the selected performance "
            "metric. They are not calibrated probabilities of "
            "finishing in the championship top three."
        )

        prediction_chart(df, entity, metric, model)

with tab2:
    st.subheader("Race Podium Model Evaluation")

    podium = load_report("podium_model_comparison.csv")

    if podium is None:
        st.warning("Podium model comparison report not found.")
    else:
        st.dataframe(
            podium, hide_index=True, use_container_width=True
        )

        fig = px.bar(
            podium,
            x="model",
            y=["accuracy", "roc_auc"],
            barmode="group",
            title="Race Podium Model Performance",
            labels={"value": "Score", "model": "Model"},
        )
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "This page currently displays saved evaluation results. "
            "Interactive Grand Prix predictions will be connected "
            "after verifying the trained model's input features."
        )

with tab3:
    st.subheader("Season Forecast Backtesting")

    backtest = load_report("season_prediction_backtest.csv")

    if backtest is None:
        st.warning("Season backtesting report not found.")
    else:
        entity_type = st.selectbox(
            "Entity",
            sorted(backtest["entity"].dropna().unique()),
        )

        filtered = backtest[
            backtest["entity"] == entity_type
        ].copy()

        metric_options = sorted(filtered["metric"].dropna().unique())
        selected_metric = st.selectbox(
            "Metric",
            metric_options,
        )

        filtered = filtered[
            filtered["metric"] == selected_metric
        ]

        fig = px.bar(
            filtered,
            x="model",
            y="mae",
            title="Historical Backtest: Mean Absolute Error",
            labels={"mae": "MAE (lower is better)"},
        )
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            filtered, hide_index=True, use_container_width=True
        )

    st.subheader("Reliability Model Evaluation")
    reliability = load_report("reliability_model_comparison.csv")

    if reliability is not None:
        st.dataframe(
            reliability, hide_index=True, use_container_width=True
        )
        st.caption(
            "Reliability ROC-AUC values are near 0.5, indicating "
            "weak discrimination in the reported evaluation."
        )
