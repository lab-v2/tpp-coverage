# Packages

[README](../README.md)

Each script is run by its path from the repository root, in the environment `uv sync` creates.

| Package | What it holds | Guide |
|---|---|---|
| [`tpp_analysis/`](tpp_analysis) | The paper's analysis: corpora, job generation, loss extraction, law fits, tables and figures | [ANALYSIS](../docs/ANALYSIS.md) |
| [`training_models/`](training_models) | Llama-style models and the distributed trainer | [TRAINING](../docs/TRAINING.md) |
| [`tpp_large_scale/`](tpp_large_scale) | The analysis of the 461-run C4 grid, on the laws of `tpp_analysis` | [large_scale](../large_scale/README.md) |
