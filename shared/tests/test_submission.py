import numpy as np
import pandas as pd
import pytest

from shared.data_loading import load_split
from shared.evaluation import persistence_predictions
from shared.prediction_files import load_predictions, save_predictions
from shared.submission import InvalidSubmissionError, build_submission


def test_persistence_submission_matches_course_output(tmp_path):
    test_split = load_split("test_features")
    submission = build_submission(
        persistence_predictions(test_split["X"]), tmp_path / "submission.csv"
    )
    assert len(submission) == 1517292
    assert submission["Id"].iloc[0] == "sample_000001_sensor_001_h01"
    assert submission["Prediction"].iloc[0] == pytest.approx(63.0)
    assert list(pd.read_csv(tmp_path / "submission.csv").columns) == [
        "Id",
        "Prediction",
    ]


def test_nan_predictions_are_rejected(tmp_path):
    test_split = load_split("test_features")
    predictions = np.full((len(test_split["sample_id"]), 12, 207), np.nan)
    with pytest.raises(InvalidSubmissionError):
        build_submission(predictions, tmp_path / "bad.csv")


def test_prediction_file_round_trip(tmp_path):
    validation = load_split("validation")
    predictions = persistence_predictions(validation["X"]).astype(np.float32)
    path = save_predictions(
        tmp_path / "persistence.npz", predictions, "validation", "Persistence"
    )
    loaded = load_predictions(path)
    assert (
        loaded["model_name"] == "Persistence" and loaded["split_name"] == "validation"
    )
    assert np.array_equal(loaded["predictions_mph"], predictions, equal_nan=True)
