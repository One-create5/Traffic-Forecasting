from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gcn_gru.config import GCNGRUConfig
from shared.paths import CLEAN_DATA_DIR


def _sensor_label_to_index(sensor_label: str) -> int:
    return int(sensor_label.split("_")[1])


def load_neighbor_table(
    num_neighbors: int, data_dir: Path = CLEAN_DATA_DIR
) -> tuple[np.ndarray, np.ndarray]:
    csv_path = data_dir / f"sensor_{num_neighbors}_nearest_neighbors.csv"
    neighbor_table = pd.read_csv(csv_path)

    row_sensor_indices = np.array(
        [_sensor_label_to_index(label) for label in neighbor_table["sensor_index"]]
    )
    if not np.array_equal(row_sensor_indices, np.arange(len(neighbor_table))):
        raise ValueError(f"{csv_path} rows are not in sensor order 0..N-1")

    index_columns = [f"neighbor_{rank}" for rank in range(1, num_neighbors + 1)]
    distance_columns = [
        f"distance_{rank}_miles" for rank in range(1, num_neighbors + 1)
    ]

    to_index = np.vectorize(_sensor_label_to_index)
    neighbor_indices = to_index(neighbor_table[index_columns].to_numpy()).astype(
        np.int64
    )
    neighbor_distances_miles = neighbor_table[distance_columns].to_numpy(
        dtype=np.float64
    )
    return neighbor_indices, neighbor_distances_miles


def build_weighted_adjacency(
    neighbor_indices: np.ndarray,
    neighbor_distances_miles: np.ndarray,
    gaussian_sigma_miles: float | None = None,
) -> np.ndarray:
    num_sensors = neighbor_indices.shape[0]
    if gaussian_sigma_miles is None:
        gaussian_sigma_miles = float(np.std(neighbor_distances_miles))

    adjacency = np.zeros((num_sensors, num_sensors), dtype=np.float32)
    weights = np.exp(-(neighbor_distances_miles**2) / (gaussian_sigma_miles**2))

    for sensor in range(num_sensors):
        for neighbor_position in range(weights.shape[1]):

            # neighbor sensor index
            neighbor = neighbor_indices[sensor, neighbor_position]

            # Weight of the neighbor
            weight = weights[sensor, neighbor_position]

            # Put the weight into adjacency
            if sensor != neighbor:
                adjacency[sensor, neighbor] = weight

    return adjacency


def symmetrize_adjacency(adjacency: np.ndarray) -> np.ndarray:
    return np.maximum(adjacency.T, adjacency)


def normalize_adjacency(adjacency: np.ndarray) -> np.ndarray:

    num_sensors = adjacency.shape[0]

    # create identity matrix
    identity = np.eye(num_sensors, dtype=np.float32)

    # add identity to adjacency
    adjacency_with_self_loops = adjacency + identity

    # calculate row sums
    row_sums = np.sum(adjacency_with_self_loops, axis=1)

    # calculate inverse square root degrees
    inverse_sqrt_degree = 1 / np.sqrt(row_sums)

    # normalize adjacency
    normalized_adjacency = (
        inverse_sqrt_degree[:, None]
        * adjacency_with_self_loops
        * inverse_sqrt_degree[None, :]
    )

    return normalized_adjacency


def build_normalized_adjacency(
    config: GCNGRUConfig, data_dir: Path = CLEAN_DATA_DIR
) -> torch.Tensor:
    neighbor_indices, neighbor_distances_miles = load_neighbor_table(
        config.num_neighbors, data_dir
    )
    adjacency = build_weighted_adjacency(
        neighbor_indices, neighbor_distances_miles, config.gaussian_sigma_miles
    )
    adjacency = symmetrize_adjacency(adjacency)
    normalized_adjacency = normalize_adjacency(adjacency)
    return torch.from_numpy(normalized_adjacency.astype(np.float32))
