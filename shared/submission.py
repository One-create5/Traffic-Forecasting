import re
from pathlib import Path

import numpy as np
import pandas as pd

from shared.data_loading import load_split
from shared.paths import DATA_DIR

ID_PATTERN = re.compile(r"^(sample_\d+)_sensor_(\d+)_h(\d+)$")
PLAUSIBLE_SPEED_RANGE_MPH = (0.0, 100.0)  # generous sanity-check bounds


class InvalidSubmissionError(Exception):
    pass


def build_submission(
    test_predictions_mph: np.ndarray, out_path: str | Path
) -> pd.DataFrame:
    test_split = load_split("test_features")
    sample_submission = pd.read_csv(DATA_DIR / "sample_submission.csv")

    forecast_horizon = test_predictions_mph.shape[1]
    num_sensors = test_predictions_mph.shape[2]
    if test_predictions_mph.shape[0] != len(test_split["sample_id"]):
        raise InvalidSubmissionError(
            f"predictions has {test_predictions_mph.shape[0]} samples, "
            f"expected {len(test_split['sample_id'])}"
        )

    row_for_sample_id = {
        sample_id: row for row, sample_id in enumerate(test_split["sample_id"])
    }

    parsed_ids = sample_submission["Id"].str.extract(ID_PATTERN)
    if parsed_ids.isna().any().any():
        bad_id = sample_submission["Id"][parsed_ids.isna().any(axis=1)].iloc[0]
        raise InvalidSubmissionError(
            f"unrecognized Id format in sample_submission.csv, e.g. {bad_id!r}"
        )

    sample_ids = parsed_ids[0].to_numpy()
    sensor_indices = parsed_ids[1].to_numpy(dtype=int)
    horizons = parsed_ids[2].to_numpy(dtype=int)

    try:
        rows = np.array([row_for_sample_id[sample_id] for sample_id in sample_ids])
    except KeyError as error:
        raise InvalidSubmissionError(
            f"sample_submission.csv references unknown sample id {error}"
        ) from error

    if (
        (sensor_indices >= num_sensors).any()
        or (horizons < 1).any()
        or (horizons > forecast_horizon).any()
    ):
        raise InvalidSubmissionError(
            "sample_submission.csv references a sensor/horizon out of range"
        )

    values = test_predictions_mph[rows, horizons - 1, sensor_indices]
    submission = pd.DataFrame({"Id": sample_submission["Id"], "Prediction": values})
    validate_submission(submission, sample_submission)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_path, index=False)
    print(f"Wrote {len(submission)}-row submission to {out_path}")
    return submission


def validate_submission(
    submission: pd.DataFrame, sample_submission: pd.DataFrame
) -> None:
    if list(submission.columns) != ["Id", "Prediction"]:
        raise InvalidSubmissionError(
            f"submission must have exactly the columns ['Id', 'Prediction'], got {list(submission.columns)}"
        )
    if len(submission) != len(sample_submission):
        raise InvalidSubmissionError(
            f"submission has {len(submission)} rows, expected exactly {len(sample_submission)}"
        )
    if not (submission["Id"].to_numpy() == sample_submission["Id"].to_numpy()).all():
        raise InvalidSubmissionError(
            "submission Ids do not exactly match sample_submission.csv, in order"
        )

    values = submission["Prediction"].to_numpy(dtype=float)
    if np.isnan(values).any():
        raise InvalidSubmissionError(
            f"submission contains {int(np.isnan(values).sum())} NaN prediction(s)"
        )
    if np.isinf(values).any():
        raise InvalidSubmissionError(
            f"submission contains {int(np.isinf(values).sum())} infinite prediction(s)"
        )

    lowest_mph, highest_mph = PLAUSIBLE_SPEED_RANGE_MPH
    num_out_of_range = int(((values < lowest_mph) | (values > highest_mph)).sum())
    if num_out_of_range > 0:
        print(
            f"WARNING: {num_out_of_range} prediction(s) fall outside [{lowest_mph}, {highest_mph}] mph."
        )

    print(
        "Submission is valid: correct row count, correct/ordered Ids, no NaN/Inf values."
    )
