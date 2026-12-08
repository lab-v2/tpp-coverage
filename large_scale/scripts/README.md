# Large-scale scripts

Command-line entry points of the large-scale analysis, run from the repository root.

| Script | Output |
|---|---|
| `run_analysis.py` | `results/` and `figures/`; `--help` lists the options |
| `co_nc_sweep.py` | `figures/winrate_vs_npairs.png` |
| `build_surface_co_nc.sh` (calls `make_surface_co_nc.py`) | `figures/surface_co_vs_nc.png` |
| `check_readme_math.py` | exit 1 if the README's math would not render on GitHub |
