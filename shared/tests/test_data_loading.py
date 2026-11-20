import numpy as np
import pytest
import torch

from shared.data_loading import (
    denormalize_speeds,
    load_normalization_stats,
    load_sensor_metadata,
    load_split,
    load_time_features,
    normalize_speeds,
)

MEAN, STD = 58.0, 12.0


def test_normalize_known_values():
    assert normalize_speeds(np.array([58.0, 70.0]), MEAN, STD) == pytest.approx(
        [0.0, 1.0]
    )


def test_round_trip_numpy_and_torch():
    speeds = np.array([[10.0, 65.5, 70.0]])
    assert np.allclose(
        denormalize_speeds(normalize_speeds(speeds, MEAN, STD), MEAN, STD), speeds
    )
    speeds_tensor = torch.tensor(speeds)
    assert torch.allclose(
        denormalize_speeds(normalize_speeds(speeds_tensor, MEAN, STD), MEAN, STD),
        speeds_tensor,
    )


def test_splits_have_expected_shapes():
    for split_name, num_samples in [
        ("train", 20549),
        ("validation", 428),
        ("test_features", 713),
    ]:
        split = load_split(split_name)
        assert split["X"].shape == (num_samples, 12, 207)
        assert split["valid_mask"].shape == (num_samples, 207)
        assert ("Y" in split) == (split_name != "test_features")
        assert load_time_features(split_name).shape == (num_samples, 4)


def test_unknown_split_name_is_rejected():
    with pytest.raises(ValueError):
        load_split("test")


def test_clean_data_files():
    train_mean, train_std = load_normalization_stats()
    assert 50 < train_mean < 65 and 5 < train_std < 20
    assert len(load_sensor_metadata()) == 207
