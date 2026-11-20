import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from shared.data_loading import denormalize_speeds
from shared.evaluation import masked_mae_numpy
from gcn_gru.losses import masked_mae_loss


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if (
        getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")
    return torch.device("cpu")


class EarlyStopping:
    def __init__(self, patience: int, min_improvement: float = 0.0):
        self.patience = patience
        self.min_improvement = min_improvement
        self.best_value = float("inf")
        self.epochs_without_improvement = 0
        self.improved = False

    def step(self, validation_value: float) -> bool:

        # check if validation MAE improved enough
        if validation_value < self.best_value - self.min_improvement:

            # store the new best validation MAE
            self.best_value = validation_value

            # reset the counter because the model improved
            self.epochs_without_improvement = 0

            # record that this epoch improved
            self.improved = True

        else:

            # increase the number of epochs without improvement
            self.epochs_without_improvement += 1

            # record that this epoch did not improve
            self.improved = False

        # stop training once patience is reached
        return self.epochs_without_improvement >= self.patience


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    train_mean_mph: float,
    train_std_mph: float,
    device: torch.device,
    gradient_clip_norm: float | None = 5.0,
) -> float:
    model.train()  # turns dropout ON
    total_loss = 0.0
    total_samples = 0
    for batch in train_loader:
        inputs = batch["inputs"].to(device)
        targets_mph = batch["targets"].to(device)
        valid_mask = batch["valid_mask"].to(device)
        batch_size = inputs.shape[0]

    for batch in train_loader:

        # move batch data to the selected device
        inputs = batch["inputs"].to(device)
        targets_mph = batch["targets"].to(device)
        valid_mask = batch["valid_mask"].to(device)

        batch_size = inputs.shape[0]

        # clear gradients from the previous batch
        optimizer.zero_grad()

        # forward pass through the GCN GRU
        normalized_predictions = model(inputs)

        # convert normalized predictions back to mph
        predictions_mph = denormalize_speeds(
            normalized_predictions, train_mean_mph, train_std_mph
        )

        # calculate masked MAE loss
        loss = masked_mae_loss(predictions_mph, targets_mph, valid_mask)

        # compute gradients through backpropagation
        loss.backward()

        # clip gradients if enabled
        if gradient_clip_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)

        # Update the model weights
        optimizer.step()

        # accumulate batch loss weighted by batch size
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def predict(
    model: nn.Module,
    data_loader: DataLoader,
    train_mean_mph: float,
    train_std_mph: float,
    device: torch.device,
) -> np.ndarray:

    model.eval()  # turns dropout OFF
    batch_predictions = []
    for batch in data_loader:
        normalized_predictions = model(batch["inputs"].to(device))
        predictions_mph = denormalize_speeds(
            normalized_predictions, train_mean_mph, train_std_mph
        )
        batch_predictions.append(predictions_mph.cpu().numpy())
    return np.concatenate(batch_predictions, axis=0).astype(np.float32)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    validation_targets_mph: np.ndarray,
    validation_mask: np.ndarray,
    optimizer: torch.optim.Optimizer,
    train_mean_mph: float,
    train_std_mph: float,
    device: torch.device,
    max_epochs: int,
    early_stopping_patience: int,
    gradient_clip_norm: float | None,
    on_new_best=None,
) -> dict:
    stopper = EarlyStopping(patience=early_stopping_patience)
    history = {"epoch": [], "train_mae": [], "validation_mae": [], "seconds": []}
    for epoch in range(1, max_epochs + 1):
        start_time = time.time()
        train_mae = train_one_epoch(
            model,
            train_loader,
            optimizer,
            train_mean_mph,
            train_std_mph,
            device,
            gradient_clip_norm,
        )
        validation_predictions = predict(
            model, validation_loader, train_mean_mph, train_std_mph, device
        )
        validation_mae = masked_mae_numpy(
            validation_predictions, validation_targets_mph, validation_mask
        )
        elapsed_seconds = time.time() - start_time

        history["epoch"].append(epoch)
        history["train_mae"].append(train_mae)
        history["validation_mae"].append(validation_mae)
        history["seconds"].append(elapsed_seconds)

        should_stop = stopper.step(validation_mae)
        marker = "  <- new best" if stopper.improved else ""
        print(
            f"epoch {epoch:3d} | train MAE {train_mae:.4f} | val MAE {validation_mae:.4f} "
            f"| {elapsed_seconds:.1f}s{marker}"
        )
        if stopper.improved and on_new_best is not None:
            on_new_best(epoch, validation_mae)
        if should_stop:
            print(
                f"Early stopping: no improvement for {early_stopping_patience} epochs."
            )
            break
    history["best_validation_mae"] = stopper.best_value
    return history
