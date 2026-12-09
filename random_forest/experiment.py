import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from random_forest.config import CHECKPOINT_DIR, RandomForestConfig
from random_forest.features import (
    build_features,
    build_targets,
    build_usual_speeds,
    feature_names,
    sample_valid_pairs,
    usual_speeds_at,
)
from shared.data_loading import load_split, load_time_features
from shared.evaluation import masked_mae_numpy

STEPS_PER_DAY = 288
SPLIT_GAP_STEPS = 24  # 2 hours, so no window overlaps both sides of the holdout split


def _fit(config: RandomForestConfig, split: dict, time_features: np.ndarray):
    usual_speeds = build_usual_speeds(split)
    rows, sensors = sample_valid_pairs(
        split["valid_mask"], config.num_train_pairs, config.random_seed
    )
    features = build_features(
        split, time_features, usual_speeds, config.num_neighbors, rows, sensors
    )
    targets = build_targets(split, rows, sensors)
    model = RandomForestRegressor(
        n_estimators=config.num_trees,
        max_depth=config.max_depth,
        min_samples_leaf=config.min_samples_leaf,
        max_features=config.max_features,
        n_jobs=config.num_jobs,
        random_state=config.random_seed,
    )
    print(f"Training pairs: {len(rows):,} | features: {features.shape[1]}")
    start_time = time.time()
    model.fit(features, targets)
    seconds = time.time() - start_time
    print(f"Fitted {config.num_trees} trees in {seconds:.1f}s")
    return model, usual_speeds, seconds


def _predict(
    model: RandomForestRegressor,
    config: RandomForestConfig,
    usual_speeds: np.ndarray,
    split: dict,
    time_features: np.ndarray,
) -> np.ndarray:
    # invalid pairs are never scored; give them the usual speed so nothing is NaN
    predictions = np.stack(
        [
            usual_speeds_at(usual_speeds, split["timestamps"], step)
            for step in range(1, config.forecast_horizon + 1)
        ],
        axis=1,
    )
    rows, sensors = np.nonzero(split["valid_mask"])
    features = build_features(
        split, time_features, usual_speeds, config.num_neighbors, rows, sensors
    )
    last_speeds = split["X"][rows, -1, sensors]
    predictions[rows, :, sensors] = last_speeds[:, None] + model.predict(features)
    return predictions.astype(np.float32)


def run_training(
    config: RandomForestConfig, checkpoint_dir: Path = CHECKPOINT_DIR
) -> dict:
    """Fit on the whole training split and save the forest. Never looks at validation."""
    print("Config:", json.dumps(config.to_dict(), indent=2))
    model, usual_speeds, seconds = _fit(
        config, load_split("train"), load_time_features("train")
    )
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{config.run_name}.joblib"
    joblib.dump(
        {
            "model": model,
            "config": config.to_dict(),
            "usual_speeds": usual_speeds,
            "feature_names": feature_names(config.num_neighbors),
            "fit_seconds": seconds,
        },
        checkpoint_path,
        compress=3,
    )
    size_mb = checkpoint_path.stat().st_size / 1e6
    print(f"Saved checkpoint: {checkpoint_path} ({size_mb:.0f} MB)")
    return {"checkpoint_path": checkpoint_path, "fit_seconds": seconds}


def _take(split: dict, index) -> dict:
    per_sample = ("X", "Y", "valid_mask", "timestamps", "sample_id")
    return {key: split[key][index] for key in per_sample}


def run_holdout(config: RandomForestConfig, holdout_days: int = 14) -> dict:
    """Score settings on the last days of TRAINING, so validation is not used for tuning.

    The holdout keeps one sample per hour, the same spacing as validation.
    """
    split, time_features = load_split("train"), load_time_features("train")
    cutoff = len(split["X"]) - holdout_days * STEPS_PER_DAY
    fit_index = slice(0, cutoff - SPLIT_GAP_STEPS)
    holdout_index = slice(cutoff, None, 12)
    fit_split, holdout_split = _take(split, fit_index), _take(split, holdout_index)

    model, usual_speeds, seconds = _fit(config, fit_split, time_features[fit_index])
    predictions = _predict(
        model, config, usual_speeds, holdout_split, time_features[holdout_index]
    )
    holdout_mae = masked_mae_numpy(
        predictions, holdout_split["Y"], holdout_split["valid_mask"]
    )
    print(f"Holdout MAE ({holdout_days} days): {holdout_mae:.4f}")
    return {"holdout_mae": holdout_mae, "fit_seconds": seconds}


def load_trained_model(checkpoint_path: str | Path):
    checkpoint = joblib.load(checkpoint_path)
    config = RandomForestConfig.from_dict(checkpoint["config"])
    return checkpoint["model"], config, checkpoint


def predict_split(
    model: RandomForestRegressor,
    config: RandomForestConfig,
    checkpoint: dict,
    split_name: str,
) -> np.ndarray:
    return _predict(
        model,
        config,
        checkpoint["usual_speeds"],
        load_split(split_name),
        load_time_features(split_name),
    )
