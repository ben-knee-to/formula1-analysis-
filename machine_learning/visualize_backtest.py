
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
VISUAL_DIR = ROOT / "visualisations"

VISUAL_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = REPORT_DIR / "season_prediction_backtest.csv"

df = pd.read_csv(REPORT_PATH)

if df.empty:
    raise ValueError("The backtest report is empty.")

# --------------------------------------------------
# CHART 1: DRIVER MODEL MAE
# --------------------------------------------------

drivers = df[df["entity"] == "driver"].copy()

for metric in drivers["metric"].unique():
    subset = drivers[drivers["metric"] == metric].copy()
    subset = subset.sort_values("mae")

    plt.figure(figsize=(9, 5))
    plt.bar(subset["model"], subset["mae"])
    plt.title(f"Driver Prediction MAE — {metric.replace('_', ' ').title()}")
    plt.xlabel("Model")
    plt.ylabel("Mean Absolute Error (lower is better)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    output = VISUAL_DIR / f"driver_backtest_{metric}.png"
    plt.savefig(output, dpi=150)
    plt.close()

    print(f"Saved: {output}")

# --------------------------------------------------
# CHART 2: CONSTRUCTOR MODEL MAE
# --------------------------------------------------

constructors = df[df["entity"] == "constructor"].copy()

for metric in constructors["metric"].unique():
    subset = constructors[constructors["metric"] == metric].copy()
    subset = subset.sort_values("mae")

    plt.figure(figsize=(9, 5))
    plt.bar(subset["model"], subset["mae"])
    plt.title(
        f"Constructor Prediction MAE — "
        f"{metric.replace('_', ' ').title()}"
    )
    plt.xlabel("Model")
    plt.ylabel("Mean Absolute Error (lower is better)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    output = VISUAL_DIR / f"constructor_backtest_{metric}.png"
    plt.savefig(output, dpi=150)
    plt.close()

    print(f"Saved: {output}")

# --------------------------------------------------
# CHART 3: MODEL MAE SUMMARY
# --------------------------------------------------

summary = (
    df.groupby(["entity", "model"], as_index=False)["mae"]
    .mean()
)

plt.figure(figsize=(10, 6))

for entity in summary["entity"].unique():
    subset = summary[summary["entity"] == entity]
    plt.plot(
        subset["model"],
        subset["mae"],
        marker="o",
        label=entity.title(),
    )

plt.title("Average MAE Across Prediction Metrics")
plt.xlabel("Model")
plt.ylabel("Mean Absolute Error")
plt.legend()
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

output = VISUAL_DIR / "season_model_mae_summary.png"
plt.savefig(output, dpi=150)
plt.close()

print(f"Saved: {output}")
print("\nBacktest visualisations complete.")
