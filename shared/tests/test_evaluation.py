import numpy as np
import pytest

from shared.data_loading import load_split
from shared.evaluation import (
    evaluate_predictions,
    mae_by_hour,
    masked_mae_numpy,
    per_horizon_mae,
    persistence_predictions,
)


def test_matches_course_scorer_on_persistence():

    validation = load_split("validation")
    metrics = evaluate_predictions(
        persistence_predictions(validation["X"]), verbose=False
    )
    assert metrics["MAE"] == pytest.approx(3.8693642407028177, abs=1e-6)
    assert metrics["RMSE"] == pytest.approx(7.533960600752727, abs=1e-6)
    assert metrics["MAPE"] == pytest.approx(9.576603670757708, abs=1e-6)


def test_masked_mae_ignores_invalid_pairs():
    targets = np.zeros((1, 12, 2))
    predictions = np.zeros((1, 12, 2))
    predictions[:, :, 1] = 1000.0
    assert masked_mae_numpy(predictions, targets, np.array([[True, False]])) == 0.0


def test_per_horizon_mae_known_values():
    targets = np.zeros((2, 12, 3))
    predictions = np.zeros((2, 12, 3))
    for horizon_index in range(12):
        predictions[:, horizon_index, :] = horizon_index + 1
    predictions[:, :, 2] = 999
    valid_mask = np.array([[True, True, False], [True, True, False]])
    errors = per_horizon_mae(predictions, targets, valid_mask)
    assert errors.shape == (12,)
    assert errors == pytest.approx(np.arange(1, 13))


def test_mae_by_hour_groups_samples():
    timestamps = np.array(
        ["2012-05-01T08:05", "2012-05-01T08:55", "2012-05-01T17:30"],
        dtype="datetime64[ns]",
    )
    targets = np.zeros((3, 12, 1))
    predictions = np.array([1.0, 3.0, 10.0])[:, None, None] * np.ones((3, 12, 1))
    errors = mae_by_hour(predictions, targets, np.ones((3, 1), bool), timestamps)
    assert errors.shape == (24,)
    assert errors[8] == pytest.approx(2.0)
    assert errors[17] == pytest.approx(10.0)
    assert np.isnan(errors[3])
