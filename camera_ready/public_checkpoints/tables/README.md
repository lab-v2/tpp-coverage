# Tables of the public-checkpoint appendix

[Reanalysis README](../README.md)

These scripts write the appendix's five tables from committed outputs, so no cell is typed by
hand. The table bodies are committed in [`../results/tables/`](../results/tables) and are the
files the paper inputs.

| Script | Reads | Writes |
|---|---|---|
| `per_study.py` | the run table `runs_expanded.csv` in the work directory | `per_study.csv`: points, sizes, N and TPP ranges per study (984 final-loss points, 12,531 in all) |
| `make_table.py` | `per_study.csv` | `public_checkpoints_studies.tex`, the ten releases |
| `tables_tex.py` | `estimates_seeds512.csv`, `regime_cells.csv` | `public_checkpoints_results.tex` and `public_checkpoints_regimes.tex` |
| `tables_a5_tex.py` | `amendment5_1b.csv` | `public_checkpoints_1b.tex` and `public_checkpoints_windows.tex` |

The three table writers read `../results/` by default and write into `tables/` in the work
directory (`--out-dir` moves it). Run from the folder above:

```bash
uv run python tables/per_study.py
uv run python tables/make_table.py
uv run python tables/tables_tex.py
uv run python tables/tables_a5_tex.py
```
