# Guides

[README](../README.md)

The guides cover the paper's main pipeline. The experiment folders (`camera_ready/`,
`large_scale/`, `cluster/`) each have their own README.

| Guide | What it covers |
|---|---|
| [DOWNLOADING](DOWNLOADING.md) | The released metrics, checkpoints and loss tables |
| [TRAINING](TRAINING.md) | Tokenizing the corpora, writing the grid's jobs, training a run |
| [ANALYSIS](ANALYSIS.md) | Fitting the laws and writing the tables |
| [VISUALIZATIONS](VISUALIZATIONS.md) | The figures |
| [NGRAM_KL](NGRAM_KL.md) | The n-gram KL divergence between train and validation splits |
| [PUBLIC_CHECKPOINTS_TESTS](PUBLIC_CHECKPOINTS_TESTS.md) | The tests and tables of the public-checkpoint reanalysis |
| [KNOWN_BEHAVIOURS](KNOWN_BEHAVIOURS.md) | What changes a reproduced number, and what to do about it |

## Full pipeline

Steps 1-3 need GPUs. Step 4 can start from the released metrics ([DOWNLOADING](DOWNLOADING.md)).

| Step | Command | Guide |
|---|---|---|
| 1. Download and tokenize the corpora | `src/tpp_analysis/dataset_downloaders/download_{wiki,cosmopedia,redpj,peso,c4}.py` | [TRAINING](TRAINING.md#1-corpora) |
| 2. Write the jobs of the trained grid | `src/tpp_analysis/generate_jobs/generate_jobs.py --dataset <DATASET>` | [TRAINING](TRAINING.md#2-the-trained-grid) |
| 3. Train (4 GPUs per run) | `src/training_models/training/dist_trainer_main.py` under `torchrun` | [TRAINING](TRAINING.md#3-training-one-run) |
| 4. Extract per-epoch losses | `src/tpp_analysis/get_results/get_results.py from_local <METRICS_DIR>` | [DOWNLOADING](DOWNLOADING.md) |
| 5. Fit the laws, write the tables | `run_analysis.py`, `run_special_analysis.py`, `run_prelim_bigtpp.py`, `generate_appendix_tables.py` | [ANALYSIS](ANALYSIS.md) |
| 6. Figures | `run_appendix_figures.sh`, notebooks in `visualizations/` | [VISUALIZATIONS](VISUALIZATIONS.md) |

Each table and figure of the paper maps to its command in
[Paper item to command](ANALYSIS.md#paper-item-to-command).
