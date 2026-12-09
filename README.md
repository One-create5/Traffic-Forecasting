# CS549 Group 6: Traffic Speed Forecasting (METR-LA)

Predict the next 60 minutes of traffic speed (12 steps of 5 minutes) at 207 Los Angeles
highway sensors from the previous 60 minutes. Leaderboard metric: MAE (Mean Absolute Error, mph).

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                             # should all pass
```

For an NVIDIA GPU, install PyTorch from the selector at pytorch.org (pick your CUDA version)
before running `pip install -r requirements.txt`. Check it with
`python -c "import torch; print(torch.cuda.is_available())"`.

## Layout

```
data/            released course data (do not edit)
clean_data/      group's cleaned data: training mean/std, time features,
                 nearest-neighbor tables, sensor metadata
shared/          code every model uses (numpy, pandas, matplotlib only, NO PyTorch)
gcn_gru/         Juan's GCN-GRU model: code, tests, and notebooks
random_forest/   Harish's Random Forest baseline: notebook and figures
<your_model>/    one folder per model, same idea
```

What lives in `shared/`:

| File | Use it for |
|---|---|
| `data_loading.py` | `load_split("train" / "validation" / "test_features")`, normalization, time features, sensor metadata |
| `evaluation.py` | `evaluate_predictions()` (same rules as the course scorer), MAE per horizon, by hour, per sensor, congested vs free flow, persistence baseline |
| `prediction_files.py` | `save_predictions()` / `load_predictions()` in one format, so models can be compared and combined |
| `submission.py` | `build_submission()` writes and checks the leaderboard CSV |
| `plots.py` | report figures (horizon chart, actual vs predicted, error by hour, sensor map, training curve) |

`shared/evaluation.py` and `shared/submission.py` were checked against the course's
`starter_code/`: same metrics and a byte-identical submission file (see `shared/tests/`).

## Data conventions

```
X           [S, 12, 207]  previous 60 min of speed (mph). NaN where valid_mask is False.
Y           [S, 12, 207]  next 60 min of speed (mph). Not in test_features.
valid_mask  [S, 207]      exclude False pairs from training and from your metrics
```

Splits: train 20,549 samples, validation 428, test 713. Normalize with the training mean and
std from `clean_data/` (`load_normalization_stats()`), never with validation or test data.

## Adding a model

1. Make a folder at the root, for example `random_forest/`, with your code and notebooks.
2. Start each notebook with the setup cell from `gcn_gru/01_train.ipynb` so `import shared` works.
3. Score with `shared.evaluation.evaluate_predictions(validation_predictions)`.
4. Save predictions with `shared.prediction_files.save_predictions(...)` to `<your_model>/outputs/`.
   Then anyone can add your model to the comparison charts (`gcn_gru/03_visualize.ipynb`,
   `OTHER_MODELS`) or average models together.
5. Keep `shared/` free of PyTorch and of model-specific code. If you change something in
   `shared/`, run `pytest` before pushing.

## Tests

```bash
pytest                       # everything
pytest shared/tests -v       # shared code only
```

## Credits

- `data/` and the logic in `shared/submission.py` and `shared/evaluation.py` come from the
  course repository (STAI-SDSU, CS549 Fall 2026).
- AI assistance: list here which parts were drafted with AI tools and how (required by
  `RULES.md` in the course repository).
