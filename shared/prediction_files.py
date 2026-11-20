from pathlib import Path

import numpy as np

from shared.data_loading import load_split


def save_predictions(
    path: str | Path, predictions_mph: np.ndarray, split_name: str, model_name: str
) -> Path:
    split = load_split(split_name)
    expected_shape = (len(split["sample_id"]), 12, split["X"].shape[2])
    if predictions_mph.shape != expected_shape:
        raise ValueError(
            f"predictions shape {predictions_mph.shape}, expected {expected_shape} "
            f"for split {split_name!r}"
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        predictions_mph=predictions_mph.astype(np.float32),
        sample_id=split["sample_id"],
        split_name=split_name,
        model_name=model_name,
    )
    return path


def load_predictions(path: str | Path) -> dict:
    stored = np.load(path, allow_pickle=False)
    split_name = str(stored["split_name"]) if "split_name" in stored else "validation"
    model_name = (
        str(stored["model_name"]) if "model_name" in stored else Path(path).stem
    )
    split = load_split(split_name)
    if not np.array_equal(stored["sample_id"], split["sample_id"]):
        raise ValueError(f"{path}: rows are not in {split_name} sample order")
    return {
        "predictions_mph": stored["predictions_mph"],
        "split_name": split_name,
        "model_name": model_name,
    }
