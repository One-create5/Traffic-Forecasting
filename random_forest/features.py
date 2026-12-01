import numpy as np
import pandas as pd

from shared.data_loading import load_sensor_metadata
from shared.paths import CLEAN_DATA_DIR

STEPS_PER_DAY = 288  # 5-minute steps
USUAL_SPEED_STEPS_AHEAD = (0, 6, 12)  # now, 30 min ahead, 60 min ahead

# Display name -> prefix of the feature names it covers (used by the importance chart).
FEATURE_GROUPS = {
    "Recent speeds (12 lags)": "lag_",
    "History summary": "history_",
    "Neighbor speed difference": "neighbor_diff_",
    "Neighbor trend": "neighbor_trend_",
    "Neighbor distance": "neighbor_miles_",
    "Time of day / weekday": "time_",
    "Sensor location": "sensor_",
    "Usual speed at that time": "usual_diff_",
}


def load_neighbors(num_neighbors: int) -> tuple[np.ndarray, np.ndarray]:
    """Neighbor sensor indices and distances in miles, both [N, K]."""
    table = pd.read_csv(
        CLEAN_DATA_DIR / f"sensor_{num_neighbors}_nearest_neighbors.csv"
    )
    ranks = range(1, num_neighbors + 1)
    indices = np.column_stack(
        [table[f"neighbor_{k}"].str.split("_").str[1].astype(int) for k in ranks]
    )
    miles = table[[f"distance_{k}_miles" for k in ranks]].to_numpy(dtype=np.float32)
    return indices, miles


def _calendar_slots(
    timestamps: np.ndarray, steps_ahead: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Weekend flag (0/1) and 5-minute slot of the day (0..287) for each timestamp."""
    times = pd.DatetimeIndex(timestamps) + pd.Timedelta(minutes=5 * steps_ahead)
    weekend = (times.day_of_week >= 5).astype(int)
    slot = (times.hour * 60 + times.minute) // 5
    return np.asarray(weekend), np.asarray(slot)


def build_usual_speeds(split: dict) -> np.ndarray:
    """Average speed per [weekend flag, 5-minute slot, sensor]. Pass TRAINING data only."""
    last_speeds = np.where(split["valid_mask"], split["X"][:, -1, :], np.nan)
    present = ~np.isnan(last_speeds)
    num_sensors = last_speeds.shape[1]

    weekend, slot = _calendar_slots(split["timestamps"])
    totals = np.zeros((2, STEPS_PER_DAY, num_sensors))
    counts = np.zeros((2, STEPS_PER_DAY, num_sensors))
    np.add.at(totals, (weekend, slot), np.nan_to_num(last_speeds, nan=0.0))
    np.add.at(counts, (weekend, slot), present)

    # a slot with no readings falls back to the sensor's overall mean
    sensor_means = totals.sum(axis=(0, 1)) / np.maximum(counts.sum(axis=(0, 1)), 1)
    usual = np.where(counts > 0, totals / np.maximum(counts, 1), sensor_means)
    return usual.astype(np.float32)


def usual_speeds_at(
    usual_speeds: np.ndarray, timestamps: np.ndarray, steps_ahead: int
) -> np.ndarray:
    """Usual speed of every sensor, steps_ahead after each timestamp. [S, N]."""
    weekend, slot = _calendar_slots(timestamps, steps_ahead)
    return usual_speeds[weekend, slot]


def feature_names(num_neighbors: int) -> list[str]:
    ranks = range(1, num_neighbors + 1)
    return (
        [f"lag_{5 * step}min" for step in range(11, -1, -1)]
        + ["history_mean", "history_std", "history_trend_55min", "history_trend_15min"]
        + [f"neighbor_diff_{k}" for k in ranks]
        + [f"neighbor_trend_{k}" for k in ranks]
        + [f"neighbor_miles_{k}" for k in ranks]
        + ["time_hour_sin", "time_hour_cos", "time_day_sin", "time_day_cos"]
        + ["time_minute_of_hour", "sensor_latitude", "sensor_longitude"]
        + [f"usual_diff_{5 * step}min" for step in USUAL_SPEED_STEPS_AHEAD]
    )


def build_features(
    split: dict,
    time_features: np.ndarray,
    usual_speeds: np.ndarray,
    num_neighbors: int,
    rows: np.ndarray,
    sensors: np.ndarray,
) -> np.ndarray:
    """One feature row per (rows[i], sensors[i]) pair, [P, F]. Every pair must be valid."""
    speeds, valid_mask = split["X"], split["valid_mask"]
    history = speeds[rows, :, sensors]  # [P, 12]
    last = history[:, -1]

    # neighbors; an invalid neighbor is replaced by the sensor's own history
    neighbor_indices, neighbor_miles = load_neighbors(num_neighbors)
    neighbors = neighbor_indices[sensors]  # [P, K]
    neighbor_first = speeds[rows[:, None], 0, neighbors]
    neighbor_last = speeds[rows[:, None], -1, neighbors]
    usable = (
        valid_mask[rows[:, None], neighbors]
        & ~np.isnan(neighbor_first)
        & ~np.isnan(neighbor_last)
    )
    neighbor_first = np.where(usable, neighbor_first, history[:, :1])
    neighbor_last = np.where(usable, neighbor_last, last[:, None])

    metadata = load_sensor_metadata()
    locations = metadata[["latitude", "longitude"]].to_numpy()[sensors]
    minute_of_hour = pd.DatetimeIndex(split["timestamps"]).minute.to_numpy()[rows]
    usual_differences = [
        usual_speeds_at(usual_speeds, split["timestamps"], steps)[rows, sensors] - last
        for steps in USUAL_SPEED_STEPS_AHEAD
    ]

    return np.column_stack(
        [
            history,
            history.mean(axis=1),
            history.std(axis=1),
            last - history[:, 0],
            last - history[:, -4],
            neighbor_last - last[:, None],
            neighbor_last - neighbor_first,
            neighbor_miles[sensors],
            time_features[rows],
            minute_of_hour,
            locations,
            *usual_differences,
        ]
    ).astype(np.float32)


def build_targets(split: dict, rows: np.ndarray, sensors: np.ndarray) -> np.ndarray:
    """Change from the last observed speed at each forecast step, [P, 12]."""
    return split["Y"][rows, :, sensors] - split["X"][rows, -1, sensors][:, None]


def sample_valid_pairs(
    valid_mask: np.ndarray, num_pairs: int, random_seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Random (sample row, sensor) pairs, drawn without replacement from the valid ones."""
    rows, sensors = np.nonzero(valid_mask)
    if num_pairs >= len(rows):
        return rows, sensors
    chosen = np.random.default_rng(random_seed).choice(
        len(rows), num_pairs, replace=False
    )
    chosen.sort()
    return rows[chosen], sensors[chosen]
