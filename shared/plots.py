from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from shared.evaluation import mae_by_hour, per_horizon_mae, per_sensor_mae

SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
SEQUENTIAL_BLUE = LinearSegmentedColormap.from_list(
    "sequential_blue", ["#cde2fb", "#6da7ec", "#2a78d6", "#0d366b"]
)
INK = "#333333"
GRID = "#e6e6e6"


def style_axes(axes) -> None:
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)


def save_figure(figure, path: str | Path, dpi: int = 200) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"Saved {path}")
    return path


def plot_training_curve(history: dict, title: str = "Training curve"):
    """history needs "epoch", "train_mae", "validation_mae" lists."""
    figure, axes = plt.subplots(figsize=(6, 3.5))
    axes.plot(
        history["epoch"],
        history["train_mae"],
        color=SERIES_COLORS[0],
        linewidth=2,
        label="train",
    )
    axes.plot(
        history["epoch"],
        history["validation_mae"],
        color=SERIES_COLORS[1],
        linewidth=2,
        label="validation",
    )
    best_epoch = history["epoch"][int(np.argmin(history["validation_mae"]))]
    axes.axvline(
        best_epoch,
        color=INK,
        linewidth=1,
        linestyle=":",
        label=f"best epoch ({best_epoch})",
    )
    axes.set_xlabel("epoch")
    axes.set_ylabel("MAE (mph)")
    axes.set_title(title)
    axes.legend(frameon=False)
    style_axes(axes)
    figure.tight_layout()
    return figure


def plot_horizon_mae(
    predictions_by_model: dict[str, np.ndarray],
    validation_split: dict,
    title: str = "Error grows with forecast horizon",
):
    """predictions_by_model: {"Model name": validation predictions [S, 12, N] in mph, ...}."""
    minutes_ahead = 5 * np.arange(1, 13)
    figure, axes = plt.subplots(figsize=(6, 3.5))
    for color, (model_name, predictions_mph) in zip(
        SERIES_COLORS, predictions_by_model.items()
    ):
        horizon_errors = per_horizon_mae(
            predictions_mph, validation_split["Y"], validation_split["valid_mask"]
        )
        axes.plot(
            minutes_ahead,
            horizon_errors,
            color=color,
            linewidth=2,
            marker="o",
            markersize=4,
            label=model_name,
        )
        axes.annotate(
            f"{horizon_errors[-1]:.2f}",
            (minutes_ahead[-1], horizon_errors[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK,
        )
    axes.set_xticks(minutes_ahead)
    axes.set_xlabel("minutes ahead (h01 = 5 ... h12 = 60)")
    axes.set_ylabel("validation MAE (mph)")
    axes.set_title(title)
    axes.legend(frameon=False)
    style_axes(axes)
    figure.tight_layout()
    return figure


def plot_actual_vs_predicted(
    predictions_mph: np.ndarray, validation_split: dict, sensor_index: int
):
    """Validation samples are spread over ~18 days, so x is sample order (sorted by time)."""
    order = np.argsort(validation_split["timestamps"])
    rows = order[validation_split["valid_mask"][order, sensor_index]]
    figure, axes = plt.subplots(figsize=(8, 3.5))
    axes.plot(
        validation_split["Y"][rows, 0, sensor_index],
        color=INK,
        linewidth=1.5,
        label="actual (5 min ahead)",
    )
    axes.plot(
        predictions_mph[rows, 0, sensor_index],
        color=SERIES_COLORS[0],
        linewidth=1.5,
        label="predicted h01 (5 min)",
    )
    axes.plot(
        predictions_mph[rows, 11, sensor_index],
        color=SERIES_COLORS[1],
        linewidth=1.5,
        label="predicted h12 (60 min)",
    )
    axes.set_xlabel("validation sample (sorted by time)")
    axes.set_ylabel("speed (mph)")
    axes.set_title(
        f"Sensor {sensor_index:03d} ({validation_split['sensor_ids'][sensor_index]})"
    )
    axes.legend(
        frameon=False,
        ncol=3,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
    )
    style_axes(axes)
    figure.tight_layout()
    return figure


def plot_mae_by_hour(
    predictions_mph: np.ndarray,
    validation_split: dict,
    title: str = "Error by hour of day",
):
    errors_by_hour = mae_by_hour(
        predictions_mph,
        validation_split["Y"],
        validation_split["valid_mask"],
        validation_split["timestamps"],
    )
    hours = validation_split["timestamps"].astype("datetime64[h]").astype(np.int64) % 24
    sample_counts = np.bincount(hours, minlength=24)
    figure, axes = plt.subplots(figsize=(8, 3.5))
    axes.bar(
        np.arange(24), np.nan_to_num(errors_by_hour), color=SERIES_COLORS[0], width=0.8
    )
    axes.set_xticks(np.arange(24))
    axes.set_xlabel(
        f"hour of day (forecast origin), {sample_counts.min()} to {sample_counts.max()} "
        f"validation samples per hour"
    )
    axes.set_ylabel("validation MAE (mph)")
    axes.set_title(title)
    style_axes(axes)
    figure.tight_layout()
    return figure


def plot_sensor_mae_map(
    predictions_mph: np.ndarray,
    validation_split: dict,
    sensor_metadata: pd.DataFrame,
    num_worst_labeled: int = 5,
):
    errors = per_sensor_mae(
        predictions_mph, validation_split["Y"], validation_split["valid_mask"]
    )
    figure, axes = plt.subplots(figsize=(7, 5))
    scatter = axes.scatter(
        sensor_metadata["longitude"],
        sensor_metadata["latitude"],
        c=errors,
        cmap=SEQUENTIAL_BLUE,
        s=36,
        edgecolors="white",
        linewidths=0.8,
    )
    worst_sensors = np.argsort(np.nan_to_num(errors, nan=-1))[-num_worst_labeled:]
    for sensor_index in worst_sensors:
        axes.annotate(
            f"{sensor_index:03d}",
            (
                sensor_metadata["longitude"][sensor_index],
                sensor_metadata["latitude"][sensor_index],
            ),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
            color=INK,
        )
    figure.colorbar(scatter, ax=axes, label="validation MAE (mph)")
    axes.set_xlabel("longitude")
    axes.set_ylabel("latitude")
    axes.set_title(f"Per-sensor error ({num_worst_labeled} worst labeled)")
    axes.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    return figure
