# Tests

[README](../README.md)

Run the suite from the repository root with `uv run pytest`. It runs in parallel and leaves out
the `paper` test. Each folder tests the component of the same name, and `conftest.py` holds the
shared paths and helpers.

| Folder | Tests |
|---|---|
| `tpp_analysis/` | `src/tpp_analysis/`: law recovery on synthetic data, the job generator, the public download, the released tables, and the paper's main analysis refit from scratch |
| `training_models/` | `src/training_models/`: loss masking, gradient accumulation, optimizers and schedules; `trainer_run/` trains on a GPU |
| `large_scale/` | `large_scale/` and `src/tpp_large_scale/`: correctness, determinism, the pipeline |
| `camera_ready/` | `camera_ready/`: both analyses rerun against their committed outputs |
| `cluster/` | `cluster/`: the task generator, the queue scripts and the audit |
| `ci/` | `.github/`: the workflows, the merge rule and `affected.py` |
| `website/` | `website/`: the page matches the talk slides, `CITATION.cff` and the README; figure text is sized to the body text |
| `poster/` | `poster/`: page size, fonts, logos, QR code, layout grid and figures of the built PDF ([poster](../poster/README.md)) |
| `repository/` | The whole tree: README, links, entry points, vocabulary, privacy |

## Markers

| Marker | Tests | Run |
|---|---|---|
| `network` | Download public data from HuggingFace | In the default run |
| `slow` | Run the full grid | In the default run |
| `paper` | Refit the paper's main analysis on every thread | `uv run pytest -n 0 -m paper` |
| `gpu` | Train on a CUDA GPU; skipped where torch sees none | `DATA_DIR=<corpora> uv run --no-sync pytest -n 0 -m gpu` |

The `gpu` tests need the CUDA build of the locked torch and a `DATA_DIR` holding
`wikipedia/{train,val}_{tokens,lengths}.bin`. Install the build after `uv sync --locked`:

```bash
uv pip install --reinstall --extra-index-url https://download.pytorch.org/whl/cu124 torch==2.5.1
```

Keep `--no-sync`: a plain `uv run` syncs to the lock first, which puts the CPU-only torch back.

## Characterization tests

A **<ins>characterization test</ins>** (`test_characterize_*.py`, helpers in `characterize.py`)
runs a module on fixed inputs and compares what it returns, writes and draws with the base
commit's output, frozen in `frozen/` beside the test. Figures are compared by their data, never
by image bytes. `TPP_FREEZE=1 uv run pytest <test>` rewrites the frozen files; run it on the
base commit only.

## Coverage

`uv run python tests/measure_coverage.py <out-dir>` measures line and branch coverage of the
suite and the `paper` test together. It writes `coverage-<sha>-with-gate.json`, and needs a
clean tree.

## CI

Every pull request and every push to `main` runs the hooks of `.pre-commit-config.yaml`,
`ruff check .` and the privacy scan.

- A push to `main` runs the whole suite and the `paper` test. It also records which files each
  test file reads (`tests/affected.py build`).
- A pull request runs only the test files its change can affect (`tests/affected.py select`),
  and the `paper` test only when its inputs changed. It runs the whole suite when the record is
  missing or a shared input changed: a `conftest.py`, `pyproject.toml`, `uv.lock`, a workflow or
  `tests/affected.py`.

A pull request may merge only when its author is a lab-v2 member, or when a member approved its
latest commit (the `pr-authorization` check).
