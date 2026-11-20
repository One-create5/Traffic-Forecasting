import importlib
import json
from pathlib import Path

import numpy as np
import torch

from gcn_gru.config import CHECKPOINT_DIR, GCNGRUConfig
from gcn_gru.datasets import make_data_loader, make_dataset
from gcn_gru.graph import build_normalized_adjacency
from gcn_gru.model import GCNGRUForecaster
from gcn_gru.trainer import choose_device, fit, predict, set_random_seed
from shared.data_loading import load_normalization_stats


def _class_path(class_object: type) -> str:
    return f"{class_object.__module__}:{class_object.__qualname__}"


def _import_class(class_path: str) -> type:
    module_name, class_name = class_path.split(":")
    return getattr(importlib.import_module(module_name), class_name)


def run_training(
    config: GCNGRUConfig,
    model_class: type = GCNGRUForecaster,
    checkpoint_dir: Path = CHECKPOINT_DIR,
) -> dict:
    print("Config:", json.dumps(config.to_dict(), indent=2))
    set_random_seed(config.random_seed)
    device = choose_device()
    print(f"Device: {device}")
    if device.type == "cpu":
        print(
            "WARNING: training on CPU. If you have a GPU, check torch.cuda.is_available()."
        )

    train_mean_mph, train_std_mph = load_normalization_stats()
    normalized_adjacency = build_normalized_adjacency(config)

    train_dataset = make_dataset("train", config, train_mean_mph, train_std_mph)
    validation_dataset = make_dataset(
        "validation", config, train_mean_mph, train_std_mph
    )
    train_loader = make_data_loader(train_dataset, config.batch_size, shuffle=True)
    validation_loader = make_data_loader(
        validation_dataset, config.batch_size, shuffle=False
    )
    print(
        f"Train samples: {len(train_dataset)} | validation samples: {len(validation_dataset)}"
    )

    model = model_class.from_config(config, normalized_adjacency).to(device)
    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"Model: {model_class.__name__} | trainable parameters: {num_parameters:,}")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{config.run_name}.pt"

    def save_checkpoint(epoch: int, validation_mae: float) -> None:
        torch.save(
            {
                "model_state": model.state_dict(),
                "config": config.to_dict(),
                "model_class": _class_path(model_class),
                "config_class": _class_path(type(config)),
                "train_mean_mph": train_mean_mph,
                "train_std_mph": train_std_mph,
                "epoch": epoch,
                "validation_mae": validation_mae,
            },
            checkpoint_path,
        )

    history = fit(
        model,
        train_loader,
        validation_loader,
        validation_targets_mph=validation_dataset.targets_mph.numpy(),
        validation_mask=validation_dataset.valid_mask.numpy(),
        optimizer=optimizer,
        train_mean_mph=train_mean_mph,
        train_std_mph=train_std_mph,
        device=device,
        max_epochs=config.max_epochs,
        early_stopping_patience=config.early_stopping_patience,
        gradient_clip_norm=config.gradient_clip_norm,
        on_new_best=save_checkpoint,
    )

    history_path = checkpoint_dir / f"{config.run_name}_history.json"
    history_path.write_text(
        json.dumps({"config": config.to_dict(), **history}, indent=2)
    )
    print(f"\nBest validation MAE: {history['best_validation_mae']:.4f}")
    print(f"Saved checkpoint: {checkpoint_path}")
    print(f"Saved history:    {history_path}")
    return {
        "checkpoint_path": checkpoint_path,
        "history_path": history_path,
        "history": history,
        "best_validation_mae": history["best_validation_mae"],
    }


def load_trained_model(checkpoint_path: str | Path, device: torch.device | None = None):
    device = device or choose_device()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config_class = _import_class(
        checkpoint.get("config_class", _class_path(GCNGRUConfig))
    )
    model_class = _import_class(
        checkpoint.get("model_class", _class_path(GCNGRUForecaster))
    )
    config = config_class.from_dict(checkpoint["config"])
    normalized_adjacency = build_normalized_adjacency(config)
    model = model_class.from_config(config, normalized_adjacency).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, config, checkpoint


def predict_split(
    model: torch.nn.Module,
    config: GCNGRUConfig,
    checkpoint: dict,
    split_name: str,
    device: torch.device | None = None,
) -> np.ndarray:
    device = device or next(model.parameters()).device
    train_mean_mph, train_std_mph = (
        checkpoint["train_mean_mph"],
        checkpoint["train_std_mph"],
    )
    dataset = make_dataset(split_name, config, train_mean_mph, train_std_mph)
    loader = make_data_loader(dataset, config.batch_size, shuffle=False)
    return predict(model, loader, train_mean_mph, train_std_mph, device)
