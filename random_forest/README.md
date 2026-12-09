# Random Forest (Harish)

One `RandomForestRegressor` shared by all 207 sensors. Each row is one (sample, sensor) pair, and
the 12 outputs are the **change from the last observed speed** at each forecast step. Predictions
are that change added back to the last observed speed.

## Notebooks (run in order)

| Notebook | Does | Writes |
|---|---|---|
| `01_train.ipynb` | trains, optional sweep scored on the last 14 days of training | `checkpoints/` |
| `02_test.ipynb` | validation metrics, per-horizon table, congested vs free flow, submission | `outputs/` |
| `03_visualize.ipynb` | report figures, comparison with other models | `figures/` |

`checkpoints/` and `outputs/` are git-ignored. For a quick check that training runs, set
`SMOKE_TEST = True` in `01_train.ipynb` (`02` and `03` load the full run).

## Code

| File | Contents |
|---|---|
| `config.py` | `RandomForestConfig`: every setting; output folders |
| `features.py` | features, targets, usual speeds, pair sampling |
| `experiment.py` | `run_training`, `run_holdout`, `load_trained_model`, `predict_split` |

## Features (41)

12 lags; mean, std and two trends; speed difference, trend and distance for the 5 nearest
neighbors; hour and weekday (`clean_data/`), minute of the hour; latitude and longitude; usual
speed now, 30 and 60 minutes ahead, relative to the last speed.

- Usual speeds come from training data only (weekday/weekend and 5-minute slot, per sensor).
- An invalid neighbor is replaced by the sensor's own history.
- Training uses all 3,891,807 valid pairs, the same data as GCN-GRU. `num_train_pairs` lowers it.

## Results

100 trees, at least 20 samples per leaf, 33% of features per split, seed 549. One run, one seed.

| Model (validation) | MAE | RMSE | MAPE | 5-min MAE | 60-min MAE | Congested MAE | Free-flow MAE |
|---|---|---|---|---|---|---|---|
| Random Forest | 3.1952 | 5.8919 | 8.5992% | 2.277 | 3.704 | 8.85 | 2.54 |
| GCN-GRU | 3.1092 | 6.3340 | 8.4912% | 2.267 | 3.649 | 9.23 | 2.40 |
| Persistence | 3.8694 | 7.5340 | 9.5766% | 2.651 | 4.881 | | |

GCN-GRU numbers are from the saved output of `gcn_gru/02_test.ipynb`.

Tuning on the last 14 days of training (`run_holdout`, persistence 4.007):

| Training pairs | `min_samples_leaf` | Holdout MAE |
|---|---|---|
| 300,000 | 10 | 3.3057 |
| 300,000 | 20 | 3.3129 |
| 300,000 | 50 | 3.3388 |
| 1,000,000 | 20 | 3.2783 |
| 3,071,586 (all before the holdout) | 20 | 3.2495 |
