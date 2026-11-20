import numpy as np

from shared.data_loading import load_split

MAPE_EPSILON_MPH = 1.0


def _expand_mask(valid_mask: np.ndarray, forecast_horizon: int) -> np.ndarray:
    return np.repeat(valid_mask[:, None, :], forecast_horizon, axis=1)


def masked_mae_numpy(
    predictions_mph: np.ndarray, targets_mph: np.ndarray, valid_mask: np.ndarray
) -> float:
    expanded_mask = _expand_mask(valid_mask, predictions_mph.shape[1])
    return float(
        np.mean(np.abs(predictions_mph[expanded_mask] - targets_mph[expanded_mask]))
    )


def compute_all_metrics(
    valid_targets: np.ndarray,
    valid_predictions: np.ndarray,
    mape_epsilon_mph: float = MAPE_EPSILON_MPH,
) -> dict:
    valid_targets = np.asarray(valid_targets, dtype=float)
    valid_predictions = np.asarray(valid_predictions, dtype=float)
    errors = valid_targets - valid_predictions
    mape_rows = np.abs(valid_targets) >= mape_epsilon_mph
    mape = (
        float(np.mean(np.abs(errors[mape_rows] / valid_targets[mape_rows])) * 100.0)
        if mape_rows.any()
        else float("nan")
    )
    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors**2))),
        "MAPE": mape,
    }


def evaluate_predictions(
    predictions_mph: np.ndarray, split_name: str = "validation", verbose: bool = True
) -> dict:
    split = load_split(split_name)
    targets_mph = split["Y"]
    if predictions_mph.shape != targets_mph.shape:
        raise ValueError(
            f"predictions shape {predictions_mph.shape} does not match "
            f"{split_name} Y shape {targets_mph.shape}"
        )
    expanded_mask = _expand_mask(split["valid_mask"], targets_mph.shape[1])
    metrics = compute_all_metrics(
        targets_mph[expanded_mask], predictions_mph[expanded_mask]
    )
    if verbose:
        print(
            f"Scored on {int(expanded_mask.sum())}/{expanded_mask.size} valid entries:"
        )
        print(f"    MAE : {metrics['MAE']:.4f}")
        print(f"    RMSE: {metrics['RMSE']:.4f}")
        print(f"    MAPE: {metrics['MAPE']:.4f}%")
    return metrics


def per_horizon_mae(
    predictions_mph: np.ndarray, targets_mph: np.ndarray, valid_mask: np.ndarray
) -> np.ndarray:
    """MAE for each forecast step. Returns [T_out]: entry 0 = h01 (5 min), 11 = h12 (60 min)."""

    # get the number of forecast steps
    num_forecast_steps = predictions_mph.shape[1]

    # store the MAE for each forecast step
    horizon_errors = np.full(num_forecast_steps, np.nan, dtype=np.float64)

    # loop through every forecast step
    for horizon_index in range(num_forecast_steps):

        # get predictions for this horizon
        horizon_predictions = predictions_mph[:, horizon_index, :]

        # get actual speeds for this horizon
        horizon_targets = targets_mph[:, horizon_index, :]

        # select only valid sensor readings
        valid_predictions = horizon_predictions[valid_mask]
        valid_targets = horizon_targets[valid_mask]

        # calculate MAE if valid readings exist
        if valid_predictions.size > 0:
            absolute_errors = np.abs(valid_predictions - valid_targets)
            horizon_errors[horizon_index] = np.mean(absolute_errors)

    return horizon_errors


def mae_by_hour(
    predictions_mph: np.ndarray,
    targets_mph: np.ndarray,
    valid_mask: np.ndarray,
    timestamps: np.ndarray,
) -> np.ndarray:
    """MAE by hour of day (0..23) of each sample's forecast origin. np.nan for empty hours."""

    # extract the hour of day for each sample
    hours = timestamps.astype("datetime64[h]").astype(int) % 24

    # initialize an array for all 24 hours
    hourly_errors = np.full(24, np.nan, dtype=np.float64)

    # loop through each hour of the day
    for hour in range(24):

        # find samples belonging to this hour
        rows = hours == hour

        # skip hours with no samples
        if not rows.any():
            continue

        # get predictions, targets, and masks for this hour
        hour_predictions = predictions_mph[rows]
        hour_targets = targets_mph[rows]
        hour_mask = valid_mask[rows]

        # expand the mask across all forecast steps
        expanded_mask = _expand_mask(hour_mask, hour_predictions.shape[1])

        # select valid predictions and actual speeds
        valid_predictions = hour_predictions[expanded_mask]
        valid_targets = hour_targets[expanded_mask]

        # calculate MAE if valid readings exist
        if valid_predictions.size > 0:
            absolute_errors = np.abs(valid_predictions - valid_targets)
            hourly_errors[hour] = np.mean(absolute_errors)

    return hourly_errors


def per_sensor_mae(
    predictions_mph: np.ndarray, targets_mph: np.ndarray, valid_mask: np.ndarray
) -> np.ndarray:
    """MAE per sensor, float array [N]. np.nan for a sensor with no valid samples."""
    num_sensors = predictions_mph.shape[2]
    errors = np.full(num_sensors, np.nan)
    for sensor_index in range(num_sensors):
        rows = valid_mask[:, sensor_index]
        if rows.any():
            errors[sensor_index] = np.mean(
                np.abs(
                    predictions_mph[rows, :, sensor_index]
                    - targets_mph[rows, :, sensor_index]
                )
            )
    return errors


def mae_by_speed_regime(
    predictions_mph: np.ndarray,
    targets_mph: np.ndarray,
    valid_mask: np.ndarray,
    congestion_threshold_mph: float = 40.0,
) -> dict:
    """Splits valid entries by the TRUE speed: congested (< threshold) vs free flow.

    The 40 mph cut-off is a judgment call. State it in the report, or try a few values.
    """
    expanded = _expand_mask(valid_mask, predictions_mph.shape[1])
    actual = targets_mph[expanded]
    predicted = predictions_mph[expanded]
    congested = actual < congestion_threshold_mph
    return {
        "congested_mae": (
            float(np.mean(np.abs(predicted[congested] - actual[congested])))
            if congested.any()
            else float("nan")
        ),
        "free_flow_mae": (
            float(np.mean(np.abs(predicted[~congested] - actual[~congested])))
            if (~congested).any()
            else float("nan")
        ),
        "congested_fraction": float(congested.mean()),
    }


def persistence_predictions(
    history_speeds_mph: np.ndarray, forecast_horizon: int = 12
) -> np.ndarray:
    """Naive baseline: repeat the last observed speed for every future step. [S, T_out, N]."""
    return np.repeat(history_speeds_mph[:, -1:, :], forecast_horizon, axis=1)
