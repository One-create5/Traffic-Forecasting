from pathlib import Path

import numpy as np
import pandas as pd

from shared.paths import CLEAN_DATA_DIR, DATA_DIR

SPLIT_NAMES = ("train", "validation", "test_features")

SPLIT_TO_TIME_FEATURE_FILE = {
    "train": "train_time_features.npy",
    "validation": "validation_time_features.npy",
    "test_features": "test_time_features.npy",
}


def load_split(split_name: str, data_dir: Path = DATA_DIR) -> dict:
    if split_name not in SPLIT_NAMES:
        raise ValueError(f"split_name must be one of {SPLIT_NAMES}, got {split_name!r}")
    path = data_dir / f"{split_name}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Is the data/ folder in the repo root?"
        )
    return dict(np.load(path, allow_pickle=False))


def load_normalization_stats(data_dir: Path = CLEAN_DATA_DIR) -> tuple[float, float]:
    train_mean_mph = float(
        np.load(data_dir / "train_mean.npy", allow_pickle=False).squeeze()
    )
    train_std_mph = float(
        np.load(data_dir / "train_std.npy", allow_pickle=False).squeeze()
    )
    return train_mean_mph, train_std_mph


def load_time_features(split_name: str, data_dir: Path = CLEAN_DATA_DIR) -> np.ndarray:
    file_name = SPLIT_TO_TIME_FEATURE_FILE[split_name]
    return np.load(data_dir / file_name, allow_pickle=False).astype(np.float32)


def load_sensor_metadata(data_dir: Path = CLEAN_DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(data_dir / "sensor_metadata.csv")


def normalize_speeds(speeds_mph, train_mean_mph: float, train_std_mph: float):

    centered_speeds = speeds_mph - train_mean_mph
    normalized_speeds = centered_speeds / train_std_mph

    return normalized_speeds


def denormalize_speeds(normalized_speeds, train_mean_mph: float, train_std_mph: float):
    scaled_speeds = normalized_speeds * train_std_mph
    speeds_mph = scaled_speeds + train_mean_mph

    return speeds_mph
