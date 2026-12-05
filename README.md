# EfficientKAN-FedProx integration

Copy the files into the matching paths in your existing thesisProject.

## Included
- `src/training/local_trainer.py` — optional FedProx proximal term; `proximal_mu=0.0` retains FedAvg behavior.
- `src/training/fedprox.py` — FedProx round loop, validation, checkpoints, CSV logs, and optional test evaluation.
- `src/training/run_training.py` — routes `algorithm: fedprox` to the new loop and leaves the existing FedAvg function in place.
- `scripts/run_efficientkan_fedprox.py` — six runs: 2 datasets × 3 alpha values.
- `notebooks/06_efficientkan_fedprox_comparison.ipynb` — plots and consolidated tables.

## Important
Your `efficientkan.py`, `model_factory.py`, `aggregation.py`, dataset loader, and existing `fedavg.py` are not replaced.

Before copying, back up:
```bash
cp src/training/local_trainer.py src/training/local_trainer.py.bak
cp src/training/run_training.py src/training/run_training.py.bak
```

The runner expects `load_federated_data()` to return `clients`, `validation`, and optionally `test`, as well as `client_samples`. If `test` is absent, training still runs but test evaluation is skipped.

The provided FedProx loop writes the same key round-log names as the notebook expects:
`results/{dataset}/EFFICIENTKAN/FEDPROX/alpha_{alpha}/logs/round_metrics.csv`

Your two model configs should both have:
```yaml
model:
  name: efficientkan
  input_dim: 32
  hidden_dims: [64]
  output_dim: 5
  grid_size: 5
  spline_order: 3
  grid_range: [-5, 5]

federated:
  algorithm: fedprox
  proximal_mu: 0.01

training:
  learning_rate: 0.001
  optimizer: adam
  local_epochs: 3
  batch_size: 64
```

Run one smoke test first:
```bash
python -m src.training.run_training --dataset standard --alpha 0.1 --model-config efficientkan_fedprox.yaml
```

Then run all six:
```bash
python scripts/run_efficientkan_fedprox.py
```

Open the notebook after both FedAvg and FedProx logs are available:
`notebooks/06_efficientkan_fedprox_comparison.ipynb`
