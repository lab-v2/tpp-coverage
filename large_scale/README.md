# TPP coverage at scale

A larger-scale test of *"Tokens-per-Parameter Coverage Is Critical for Robust LLM Scaling Law
Extrapolation"* ([arXiv 2605.08541](https://arxiv.org/abs/2605.08541)): 461 runs on C4, models to
354M non-embedding parameters, tokens per parameter (TPP, training tokens over total parameters)
from 20 to 200. The analysis reuses the paper's code in this repository (`src/tpp_analysis`,
parity-checked on every run).

## Design grid

5 model sizes by 7 TPP targets, a partial grid of 29 cells. Each cell keeps its best-loss run.
The 24 cells with at most 85M parameters are the training cells; the 5 cells at 354M are the
holdout.

| Non-embedding parameters | TPP targets present | Cells |
| --- | --- | --- |
| 57K   | 20, 29, 43, 63, 93, 136 | 6 |
| 397K  | 20, 29, 43, 63, 93, 136 | 6 |
| 10.6M | 29, 43, 63, 93, 136, 200 | 6 |
| 85M   | 29, 43, 63, 93, 136, 200 | 6 |
| 354M  | 20, 29, 43, 63, 93 | 5 |

![Design grid](figures/design_grid.png)

## Results

A design is the set of training cells at a subset $S$ of the TPP targets $k$. Its coverage is the
paper's

$$V_K(S) = \mathrm{Var}\left( \lbrace k^{-\beta} : k \in S \rbrace \right), \qquad \beta = 0.971,$$

where $\beta$ is the paper's fitted Chinchilla data exponent on C4. A pair is two designs with the
same number of training cells (at least 6): the one with lower coverage takes the collinear (CO)
role, the other the non-collinear (NC) role. Each design is fitted with the Chinchilla law by the
paper's fitter (20 restarts, fit seed 40) and scored on the holdout. There are 886 pairs.

The pair with the widest holdout $R^2$ margin is CO = {136, 200} against NC = {20, 43}: holdout
$R^2$ is +0.78 for NC and -1.95 for CO.

![CO vs NC surface](figures/surface_co_vs_nc.png)

The win rate is the share of pairs in which NC has the lower holdout RMSE (ties count for CO).
Over the 100 pairs with the largest ratio of NC coverage to CO coverage, it stays in
[0.80, 0.93] (mean 0.91), above the chance level of one half.

![Win rate over top pairs](figures/winrate_vs_npairs.png)

Another fit seed (`FIT_SEED` in the environment) moves the holdout RMSEs and the curve; the pairs
and their ranking depend on coverage alone and stay the same.

## Limitations

Both designs of a pair are TPP subsets of this one grid. The paper's NC designs are budget-matched
bounding boxes, which this grid does not hold.

## Reproducing

From the repository root, after `uv sync`:

```bash
uv run python large_scale/scripts/run_analysis.py               # results/ and figures/
uv run python large_scale/scripts/run_analysis.py --check-only  # parity with the paper's fitters
uv run python large_scale/scripts/co_nc_sweep.py                # the win-rate figure
bash large_scale/scripts/build_surface_co_nc.sh                 # the surface figure
uv run pytest tests/large_scale -n auto
```

`report.tex` hardcodes its numbers: after a rerun that moves one, compare `results/results.json`
with the report's tables before rebuilding `report.pdf` (`latexmk -pdf report.tex`).

## Layout

| Path | Contents |
|---|---|
| `data/data_final_metrics.csv` | per-run final metrics, the analysis input |
| [`scripts/`](scripts/README.md) | command-line entry points |
| `results/` | `results.json` and `envelope.csv` (the 29-cell best-loss grid) |
| `figures/` | committed figures; `figures/tikz/` is the source of the design-grid figure |
| `report.tex`, `report.pdf` | the written report |
| `UPSTREAM_NOTES.md` | what is reused from the paper's code |
| [`src/tpp_large_scale/`](../src/tpp_large_scale) | the analysis package |
| [`tests/large_scale/`](../tests/large_scale) | its tests |
