# Camera-ready analyses

[README](../README.md)

Two analyses added for the camera-ready version of the paper. Each folder holds its protocol,
fixed before any result was read (`CRITERIA.md`), its scripts and its committed outputs.

| Folder | What it holds |
|---|---|
| [`grid_classification/`](grid_classification/README.md) | The paper's design criterion applied to the 24 published scaling-law designs whose tokens-per-parameter ratios can be recovered |
| [`public_checkpoints/`](public_checkpoints/README.md) | The criterion tested on ten public training-loss releases |

Tests: `uv run pytest tests/camera_ready -n auto`.
