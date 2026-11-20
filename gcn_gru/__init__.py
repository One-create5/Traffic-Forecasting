"""GCN-GRU traffic speed forecaster (Juan Mateos).

GCN = Graph Convolutional Network: mixes each sensor's features with its neighbors'.
GRU = Gated Recurrent Unit: reads the 12 history steps one at a time and keeps a memory.

    config.py      all settings (GCNGRUConfig) and this model's output folders
    graph.py       nearest-neighbor table -> normalized adjacency matrix A_hat
    datasets.py    shared numpy data -> PyTorch tensors [B, 12, N, F]
    layers.py      GraphConvolution (one weight per hop) and GraphConvGRUCell
    model.py       GCNGRUForecaster: GRU cell over 12 steps + linear output head
    losses.py      masked MAE loss (PyTorch)
    trainer.py     training loop, early stopping, prediction
    experiment.py  run_training / load_trained_model / predict_split (used by the notebooks)

Notebooks: 01_train.ipynb, 02_test.ipynb, 03_visualize.ipynb
"""
