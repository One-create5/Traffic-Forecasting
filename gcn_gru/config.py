from dataclasses import asdict, dataclass
from pathlib import Path

GCN_GRU_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = GCN_GRU_DIR / "checkpoints"
OUTPUT_DIR = GCN_GRU_DIR / "outputs"
FIGURE_DIR = GCN_GRU_DIR / "figures"
FINAL_MODEL_DIR = GCN_GRU_DIR / "final_model"

NUM_TIME_FEATURES = 4  # [sin(hour), cos(hour), sin(day_of_week), cos(day_of_week)]


@dataclass
class GCNGRUConfig:
    num_neighbors: int = 5
    gaussian_sigma_miles: float | None = None
    num_propagation_hops: int = 5
    use_time_features: bool = True
    hidden_size: int = 256
    dropout: float = 0.0
    forecast_horizon: int = 12
    learning_rate: float = 1.5e-3
    weight_decay: float = 0.0
    batch_size: int = 64
    max_epochs: int = 150
    early_stopping_patience: int = 10
    gradient_clip_norm: float = 5.0
    random_seed: int = 549
    max_train_samples: int | None = None

    @property
    def input_size(self) -> int:
        return 1 + (NUM_TIME_FEATURES if self.use_time_features else 0)

    @property
    def run_name(self) -> str:
        time_tag = "time" if self.use_time_features else "notime"
        return (
            f"gcn_gru_k{self.num_neighbors}_hops{self.num_propagation_hops}"
            f"_h{self.hidden_size}_{time_tag}"
            f"_lr{self.learning_rate:g}_bs{self.batch_size}"
            f"_do{self.dropout:g}_seed{self.random_seed}"
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "GCNGRUConfig":
        return cls(**values)
