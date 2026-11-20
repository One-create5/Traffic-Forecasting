import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from gcn_gru.config import GCNGRUConfig
from shared.data_loading import load_split, load_time_features, normalize_speeds


def build_model_inputs(
    history_speeds_mph: np.ndarray,
    time_features: np.ndarray,
    train_mean_mph: float,
    train_std_mph: float,
    use_time_features: bool,
) -> np.ndarray:
    # normalize the historical speeds
    normalized_speeds = normalize_speeds(
        history_speeds_mph, train_mean_mph, train_std_mph
    )

    # replace NaN values with 0
    normalized_speeds = np.nan_to_num(normalized_speeds, nan=0.0)

    # add feature dimension
    speed_features = normalized_speeds[..., None]

    # handle time features
    if not use_time_features:
        return speed_features

    # Reshape and broadcast time features
    reshaped_time_features = time_features.reshape(-1, 1, 1, 4)

    # combine speed and time features
    num_samples, num_history_steps, num_sensors = history_speeds_mph.shape
    broadcasted_time_features = np.broadcast_to(
        reshaped_time_features, (num_samples, num_history_steps, num_sensors, 4)
    )

    model_inputs = np.concatenate((speed_features, broadcasted_time_features), axis=-1)

    return model_inputs


class TrafficWindowDataset(Dataset):
    def __init__(
        self,
        inputs: np.ndarray,
        targets_mph: np.ndarray | None,
        valid_mask: np.ndarray,
        sample_ids: np.ndarray,
        timestamps: np.ndarray,
    ):
        self.inputs = torch.from_numpy(np.ascontiguousarray(inputs, dtype=np.float32))
        if targets_mph is None:
            targets_mph = np.zeros(
                inputs.shape[:2] + (inputs.shape[2],), dtype=np.float32
            )
        self.targets_mph = torch.from_numpy(
            np.nan_to_num(targets_mph, nan=0.0).astype(np.float32)
        )
        self.valid_mask = torch.from_numpy(valid_mask.astype(bool))
        self.sample_ids = sample_ids
        self.timestamps = timestamps

    def __len__(self) -> int:
        return self.inputs.shape[0]

    def __getitem__(self, index: int) -> dict:
        return {
            "inputs": self.inputs[index],
            "targets": self.targets_mph[index],
            "valid_mask": self.valid_mask[index],
        }


def make_dataset(
    split_name: str, config: GCNGRUConfig, train_mean_mph: float, train_std_mph: float
) -> TrafficWindowDataset:
    split = load_split(split_name)
    time_features = load_time_features(split_name)

    history_speeds_mph = split["X"]
    targets_mph = split.get("Y")
    valid_mask = split["valid_mask"]
    sample_ids = split["sample_id"]
    timestamps = split["timestamps"]

    if split_name == "train" and config.max_train_samples is not None:
        keep = slice(0, config.max_train_samples)
        history_speeds_mph, targets_mph = history_speeds_mph[keep], targets_mph[keep]
        valid_mask, time_features = valid_mask[keep], time_features[keep]
        sample_ids, timestamps = sample_ids[keep], timestamps[keep]

    inputs = build_model_inputs(
        history_speeds_mph,
        time_features,
        train_mean_mph,
        train_std_mph,
        config.use_time_features,
    )
    return TrafficWindowDataset(inputs, targets_mph, valid_mask, sample_ids, timestamps)


def make_data_loader(
    dataset: TrafficWindowDataset, batch_size: int, shuffle: bool
) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)
