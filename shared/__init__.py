"""Code every model in the team uses.

Rule for this package: numpy, pandas, and matplotlib only. No PyTorch, so the
scikit-learn baselines can use it without installing torch.

    paths.py             where the data folders are
    data_loading.py      load a split, normalization, time features, sensor metadata
    evaluation.py        masked MAE / RMSE / MAPE, per horizon, by hour, per sensor,
                         congested vs free flow, persistence baseline
    prediction_files.py  save / load a model's predictions in one shared format
    submission.py        write and check the leaderboard submission.csv
    plots.py             report figures
"""
