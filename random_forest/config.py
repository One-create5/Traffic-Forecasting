from dataclasses import asdict, dataclass
from pathlib import Path

RANDOM_FOREST_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = RANDOM_FOREST_DIR / "checkpoints"
OUTPUT_DIR = RANDOM_FOREST_DIR / "outputs"
FIGURE_DIR = RANDOM_FOREST_DIR / "figures"


@dataclass
class RandomForestConfig:
    num_trees: int = 100
    max_depth: int | None = None
    min_samples_leaf: int = 20
    max_features: float = 0.33  # fraction of features considered at each split
    num_train_pairs: int = 3_891_807  # (sample, sensor) pairs; usin all data
    num_neighbors: int = 5
    forecast_horizon: int = 12
    random_seed: int = 549
    num_jobs: int = -1  # CPU cores, -1 to use all avail cores

    @property
    def run_name(self) -> str:
        depth_tag = "none" if self.max_depth is None else self.max_depth
        return (
            f"random_forest_t{self.num_trees}_d{depth_tag}"
            f"_leaf{self.min_samples_leaf}_mf{self.max_features:g}"
            f"_n{self.num_train_pairs}_k{self.num_neighbors}_seed{self.random_seed}"
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "RandomForestConfig":
        return cls(**values)
