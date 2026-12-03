from pathlib import Path
import uuid

import matplotlib
matplotlib.use("Agg")  # Backend-safe; no GUI window
import matplotlib.pyplot as plt
import pandas as pd

from .config import MODEL_FEATURE_ORDER
from .model_inference import (
    load_model,
    get_class0_shap_values
)


def generate_shap_visualization(features, output_folder):
    model = load_model()

    X = pd.DataFrame([features], columns=MODEL_FEATURE_ORDER)

    shap_values = get_class0_shap_values(model, X)

    # Sort by absolute contribution, with the largest at the top
    shap_values = shap_values.reindex(
        shap_values.abs().sort_values(ascending=True).index
    )

    feature_names = [
        feature.replace("_", " ").title()
        for feature in shap_values.index
    ]

    values = shap_values.values

    colors = [
        "#16A34A" if value > 0 else "#DC6262"
        for value in values
    ]

    fig, ax = plt.subplots(figsize=(11, 8))

    positions = range(len(feature_names))

    ax.barh(
        positions,
        values,
        color=colors,
        height=0.65
    )

    ax.set_yticks(positions)
    ax.set_yticklabels(feature_names)

    ax.axvline(0, color="black", linewidth=1)

    # Hide numeric SHAP values on the x-axis
    ax.set_xticks([])

    ax.set_title("Feature Contributions to Acceptance Prediction")
    ax.set_xlabel("Relative contribution (numeric values hidden)")

    ax.text(
        0.02, 1.02,
        "← Away from acceptance",
        transform=ax.transAxes,
        color="#DC6262"
    )

    ax.text(
        0.98, 1.02,
        "Towards acceptance →",
        transform=ax.transAxes,
        color="#16A34A",
        ha="right"
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

    ax.grid(axis="y", visible=False)

    plt.tight_layout()

    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    filename = f"{uuid.uuid4().hex}.png"
    output_path = output_folder / filename

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return filename