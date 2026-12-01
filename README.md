# Formula 1 Analytics & Machine Learning

An end-to-end Formula 1 data analytics project exploring historical race results, driver performance, constructor performance, qualifying results, and race reliability. The project also includes a machine learning pipeline for analysing driver and constructor season-level performance.

## Project Overview

This project uses historical Formula 1 data to identify performance trends, compare drivers and constructors, investigate retirement patterns, and explore whether historical season statistics can help predict future performance.

The project combines exploratory data analysis (EDA), interactive visualisation, data preparation, and machine learning into a single portfolio project.

## Objectives

- Identify the drivers with the most career wins, podiums, points, and race starts.
- Compare constructor wins, points, and championship achievements.
- Analyse qualifying performance and the relationship between pole position and race wins.
- Investigate starting-grid positions and finishing positions.
- Track Formula 1 participation and race activity across seasons.
- Analyse retirements, DNF rates, and reliability trends.
- Compare driver and constructor performance by season.
- Build machine learning models using historical season-level statistics.
- Evaluate model predictions against historical results and baseline approaches.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Data processing and analysis |
| Pandas | Data cleaning, transformation, and aggregation |
| NumPy | Numerical operations |
| Plotly | Interactive dashboard visualisations |
| Streamlit | Interactive web dashboard |
| Scikit-learn | Machine learning and model evaluation |
| Joblib | Saving and loading trained models |
| Git and GitHub | Version control and portfolio presentation |

## Project Structure

The exact structure may vary depending on the files in your local project.

```text
Formula1/
│
├── data/
│   ├── raw/
│   │   ├── races.csv
│   │   ├── drivers.csv
│   │   ├── constructors.csv
│   │   ├── results.csv
│   │   ├── qualifying.csv
│   │   ├── circuits.csv
│   │   ├── status.csv
│   │   └── ...
│   │
│   └── processed/
│       ├── f1_driver_season_stats.csv
│       ├── f1_constructor_season_stats.csv
│       └── ...
│
├── machine_learning/
│   ├── build_season.py
│   ├── build_prediction_features.py
│   └── predict_next_season.py
│
├── models/
│   └── Saved machine learning models
│
├── reports/
│   └── Generated prediction reports
│
├── eda_dashboard.py
├── requirements.txt
└── README.md
```

*Note: Adjust the tree to match the actual filenames and folders in your repository.*

## Data Sources

The project uses historical Formula 1 datasets containing information such as:

- Race schedules and circuits
- Driver and constructor details
- Race results and championship points
- Qualifying results
- Driver and constructor standings
- Lap times and pit stops, where available
- Race status and retirement information

The dataset used in the project currently covers historical seasons through 2024. Confirm the date range of your local source files before publishing results.

If you add newer race data, rerun the data preparation and prediction pipeline so that the dashboard and models use the updated dataset.

## Exploratory Data Analysis

The Streamlit dashboard is designed to organise Formula 1 analysis into several areas.

### 1. Driver Performance

Investigate career and season-level driver achievements, including:

- Race wins
- Podium finishes
- Championship titles
- Total championship points
- Race starts
- Qualifying and starting-grid performance

Career totals and individual-season statistics should be clearly distinguished to avoid misleading comparisons.

### 2. Constructor Performance

Compare teams using measures such as:

- Career race wins
- Championship titles
- Total points
- Average finishing position
- Best race finish
- Performance across individual seasons

### 3. Qualifying and Race Finishes

Explore the relationship between qualifying and race outcomes.

Questions include:

- How often does a driver starting from pole position win the race?
- Which drivers and constructors have the strongest starting positions?
- How much position does a driver typically gain or lose during a race?

### 4. Season Statistics

Compare driver and constructor performance over time.

Possible measures include:

- Wins and podiums per season
- Points per season
- Average finishing position
- Average grid position
- Championship results

### 5. Reliability and Retirements

Investigate race reliability using:

- DNF counts and rates
- DNF rates by season
- Constructors with the most recorded DNFs
- Common retirement reasons
- Race records associated with retirements

**Interpretation note:** A retirement is not necessarily caused by mechanical failure. Retirement status data should be interpreted carefully, and the method used to classify DNFs should be documented.

## Machine Learning Pipeline

The machine learning component aggregates race-level data into driver-season and constructor-season datasets before building prediction features.

### Data preparation

The pipeline includes:

1. Aggregating race results into season-level performance statistics.
2. Creating historical or lagged features from previous seasons.
3. Preparing model input datasets.
4. Training and evaluating prediction models.
5. Generating prediction reports.

### Models

The project includes:

- Ridge Regression
- Random Forest Regression
- A previous-season baseline for comparison

The baseline is important because Formula 1 performance can be strongly influenced by continuity between seasons. A complex model is not necessarily better than a simple baseline.

### Evaluation

Model performance is evaluated using historical training and testing periods. The existing setup trains on seasons through 2014 and evaluates on seasons from 2015 through 2024.

The model results should be interpreted as estimates of season-level performance, not guaranteed race outcomes.

**Forecasting limitation:** Predictions generated from data through 2024 represent a 2025-style forecast based on 2024 features. They should not be described as a current 2027 forecast without incorporating the appropriate newer historical data and rebuilding the pipeline.

## Installation

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Formula1
```

Replace the placeholder with your actual GitHub repository URL.

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use the Python executable inside `.venv` directly or follow your local Python environment policy.

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the dashboard

```bash
streamlit run app.py
```

Streamlit should open the dashboard in your default browser. If it does not, use the local URL printed in the terminal.

## Running the Machine Learning Pipeline

Run the scripts from the project root, in the following order:

```bash
python machine_learning/build_season.py
python machine_learning/build_prediction_features.py
python machine_learning/predict_next_season.py
```

Run these commands after checking that the required source data files are available and the scripts' expected paths match your project.

The pipeline generates processed season-level datasets, prediction features, and prediction reports. Trained model files are stored in the `models/` directory when generated by the training workflow.

## Key Questions This Project Explores

- Which drivers have accumulated the most wins, podiums, and points?
- Which constructors have achieved the strongest historical results?
- How strongly is pole position associated with winning a race?
- How does starting position relate to finishing position?
- How have driver and constructor performances changed over time?
- Which seasons and constructors show higher recorded retirement rates?
- Do machine learning models outperform a previous-season baseline?

## Limitations

- Historical datasets may contain missing values or differences in how results are recorded across eras.
- Championship points systems have changed over time, which affects comparisons across seasons.
- Constructor names and team identities may change between seasons.
- DNF classifications depend on the source status data and the classification logic used.
- Machine learning predictions are affected by historical data quality and the features available.
- Historical season-level predictions do not account automatically for all future changes in regulations, teams, drivers, or car performance.

## Future Improvements

- Incorporate newer Formula 1 seasons and validate the updated pipeline.
- Add automated data-quality checks.
- Improve the model evaluation process with year-by-year backtesting.
- Compare models against simple and historical baselines.
- Add interactive filters for season, driver, and constructor.
- Add circuit-level analysis and qualifying-to-race performance comparisons.
- Publish the dashboard through an appropriate hosting platform.
- Document model performance using appropriate regression metrics and clearly labelled charts.

## Author

**Benito van der Merwe**

## Disclaimer

This is an independent educational and portfolio project. Formula 1 names and historical results are used for analytical purposes. The project is not affiliated with or endorsed by Formula 1 or its teams.
