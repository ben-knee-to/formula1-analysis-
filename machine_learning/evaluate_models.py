
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    classification_report,
)

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "processed" / "f1_ml_features.csv"
MODEL_DIR = ROOT_DIR / "models"
VISUAL_DIR = ROOT_DIR / "visualisations"

VISUAL_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH, low_memory=False)

numeric_features = [
    "grid",
    "circuitId",
    "driver_age",
    "previous_points",
    "previous_wins",
    "previous_podiums",
    "points_last_3",
    "wins_last_3",
]

categorical_features = ["driverId", "constructorId"]

features = [
    col for col in numeric_features + categorical_features
    if col in df.columns
]

df = df.dropna(subset=["target_podium", "year"]).copy()
df["target_podium"] = df["target_podium"].astype(int)

# Keep the same chronological test period as training.
test = df[df["year"] >= 2019].copy()

X_test = test[features]
y_test = test["target_podium"]

models = {
    "Logistic Regression": (
        MODEL_DIR / "logistic_regression_podium_model.joblib"
    ),
    "Random Forest": (
        MODEL_DIR / "random_forest_podium_model.joblib"
    ),
}

for name, model_path in models.items():
    print(f"\n{'=' * 55}")
    print(name)
    print("=" * 55)

    model = joblib.load(model_path)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["No podium", "Podium"],
            zero_division=0,
        )
    )

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=[0, 1],
        display_labels=["No podium", "Podium"],
        ax=ax,
        colorbar=False,
    )
    ax.set_title(f"{name} - Confusion Matrix")
    fig.tight_layout()

    filename = name.lower().replace(" ", "_")
    fig.savefig(
        VISUAL_DIR / f"{filename}_confusion_matrix.png",
        dpi=150,
    )
    plt.close(fig)

    # ROC curve
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(
        y_test,
        probabilities,
        ax=ax,
        name=name,
    )
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_title(f"{name} - ROC Curve")
    fig.tight_layout()
    fig.savefig(
        VISUAL_DIR / f"{filename}_roc_curve.png",
        dpi=150,
    )
    plt.close(fig)

    # Precision-recall curve
    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(
        y_test,
        probabilities,
        ax=ax,
        name=name,
    )
    ax.set_title(f"{name} - Precision-Recall Curve")
    fig.tight_layout()
    fig.savefig(
        VISUAL_DIR / f"{filename}_precision_recall.png",
        dpi=150,
    )
    plt.close(fig)

    print("Evaluation charts saved.")


print("\nEvaluation complete.")
