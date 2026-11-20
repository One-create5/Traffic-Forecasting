# GCN-GRU (Juan Mateos)

GCN = Graph Convolutional Network: mixes each sensor's features with its neighbors' features.
GRU = Gated Recurrent Unit: reads the 12 history steps one at a time and keeps a memory per sensor.

The graph connects each sensor to its 5 nearest sensors, with edge weight
`exp(-distance² / σ²)`. Inside every GRU gate, a graph convolution sums one learned term per hop:
`X W_0 + (Â X) W_1 + ... + (Â^K X) W_K`, so the model can weigh a sensor's own speed and each
distance (K = 5 hops) separately. After 12 steps, a linear layer turns each sensor's memory into
its 12 predictions.

## Notebooks (run in order)

| Notebook | Does | Writes |
|---|---|---|
| `01_train.ipynb` | trains, early stopping on validation MAE, optional multi-seed sweep | `checkpoints/` |
| `02_test.ipynb` | validation metrics, per-horizon table, congested vs free flow, submission | `outputs/` |
| `03_visualize.ipynb` | report figures, optional comparison with other models | `figures/` |

`02` and `03` use the checkpoint in `final_model/`. To run everything quickly as a check,
set `SMOKE_TEST = True` in `01_train.ipynb` (tiny model, about a minute on CPU).

## Code

| File | Contents |
|---|---|
| `config.py` | `GCNGRUConfig`: every setting, defaults = tuned values; output folders |
| `graph.py` | nearest-neighbor table -> weighted, symmetric, normalized adjacency `Â` |
| `datasets.py` | shared numpy data -> tensors `[B, 12, N, F]` (speed + 4 time features) |
| `layers.py` | `GraphConvolution` (one weight per hop), `GraphConvGRUCell` |
| `model.py` | `GCNGRUForecaster` |
| `losses.py` | masked MAE loss |
| `trainer.py` | training loop, early stopping, prediction |
| `experiment.py` | `run_training`, `load_trained_model`, `predict_split` (what the notebooks call) |

## Final settings and results

| Setting | Value |
|---|---|
| Neighbors (k) | 5 |
| Propagation hops (K) | 5 |
| Hidden size | 256 |
| Learning rate | 1.5e-3 (Adam) |
| Batch size | 64 |
| Dropout | 0 |
| Early stopping | patience 10, max 150 epochs |

Validation MAE: **3.110 ± 0.001** over 3 seeds (persistence baseline: 3.869).
Final checkpoint (seed 123): MAE 3.1092, 5-minute MAE 2.267, 60-minute MAE 3.649,
congested (< 40 mph) MAE 9.23, free-flow MAE 2.40.

## Building on this model (Sid)

Don't edit these files to try an idea. Write your own class in a new file and pass it in:

```python
from dataclasses import dataclass
from gcn_gru.config import GCNGRUConfig
from gcn_gru.model import GCNGRUForecaster

@dataclass
class ImprovedConfig(GCNGRUConfig):
    my_new_setting: int = 3               

class ImprovedForecaster(GCNGRUForecaster):  
    @classmethod
    def from_config(cls, config, normalized_adjacency): ...
    def forward(self, history_inputs): ...   
```