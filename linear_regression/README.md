# Linear Regression and Historical Average Baselines (Elmer)

Baseline models for METR-LA traffic speed forecasting (CS549), built on the team's `shared/` helpers.

## Files
- `Baseline_LinearRegression_Elmer.ipynb`: per-sensor Linear Regression, Persistence, and Historical Average, with metrics from `shared.evaluation`
- `historical_average.py`: Historical Average lookup-table functions (`build_lookup_table`, `predict_from_table`), adapted from the course-provided `baseline_2_historical_average.py`
- `__init__.py`: package marker with a short description

## How to run
1. Clone the repo and place the data files in `data/` (not tracked in git).
2. Install numpy, pandas, and scikit-learn.
3. Open the notebook and choose Run All. The first cell puts the repo root on `sys.path` so the `shared` and `linear_regression` imports work.

## Results (shared validation set)

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| Linear Regression | 3.8408 | 6.8767 | 10.4536% |
| Persistence | 3.8694 | 7.5340 | 9.5766% |
| Historical Average | to be added after the final rerun | | |

## Notes
- Generated submission CSVs are not committed.