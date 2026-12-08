# Intervals of the public-checkpoint appendix

[Reanalysis README](../README.md)

The scripts behind the intervals the appendix prints. They read the 512-seed tables
`results_E_seeds512.csv` and `results_X_seeds512.csv.gz` from the work directory. Their committed
outputs are in [`../results/`](../results).

| Script | Output | What the appendix prints from it |
|---|---|---|
| `vk_ratio_boot.py` | `vk_ratio_boot.csv`, `vk_ratio_boot_ge1B_windows.csv` | the median margin ratio per size band, 5.8 below 1B and 3.7 at 1B and above; below 1 in 3 of 13 windows |
| `ratio_of_medians_boot.py` | `ratio_of_medians_boot.csv` | the ratio of the two medians, 0.64 |
| `vk_ratio_seeds.py` | `vk_ratio_seeds.csv` | the intervals of those three statistics, from 30 seeds' draws pooled (300,000): [5.4, 6.9], [2.1, 5.6] and [0.2, 1.3] |
| `regime_cells.py` | `regime_cells.csv` | every regime cell, at 200,000 draws: the regime table, each pair classified by its collinear subset alone (NC wins 47% / 50% at kappa_target 100), and the regime test inside each size band |
| `regime_by_band_ci.py` | `regime_by_band_ci.csv` | the size-band cells at the protocol's 2,000 draws |
| `co_only_regime.py` | `co_only_regime.csv` | the collinear-only cells at the protocol's 2,000 draws |
| `median_ci.py` | (module) | the window-cluster interval of a median at 200,000 draws |

The two 2,000-draw tables hold the same pairs, win rates and medians as `regime_cells.csv`. One
verdict differs: in windows centred at 1B and above, the five releases' same-regime cell at
kappa_target 100 excludes zero at 2,000 draws and only just contains it at 200,000.

Run from the folder above (times on 480 cores):

```bash
uv run python intervals/vk_ratio_boot.py --workers "$(nproc)"      # ~15 s
uv run python intervals/ratio_of_medians_boot.py                    # ~35 s
uv run python intervals/vk_ratio_seeds.py --workers "$(nproc)"     # ~1 min
uv run python intervals/regime_cells.py --workers "$(nproc)"       # ~35 min
uv run python intervals/regime_by_band_ci.py --workers "$(nproc)"  # ~25 s
uv run python intervals/co_only_regime.py --workers "$(nproc)"     # ~40 s
```
