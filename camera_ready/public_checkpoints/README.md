# Reanalysis of public training-loss releases

[README](../../README.md)

Numbering: the files here cite the submitted paper's "Prop. 2 / Eq. 5"; in the camera-ready
paper that threshold is Proposition 1, Eq. 2. Their "Regime A" and "Regime B" label a design by
V_K < tau_K or V_K >= tau_K; the paper's Theorem 1 names its regimes by the number of rays
(Regime A: K = 1; Regime B: K >= 2 with a full-rank Jacobian).

Does the paper's criterion predict extrapolation error on scaling-law data we did not generate,
and does the effect hold at large model sizes? Ten published studies release per-run losses with
a recoverable parameter count N and token count D, over several model sizes and
tokens-per-parameter (TPP) ratios D/N. Five of them give 984 fully trained runs (the E corpus).
The other five add 11,547 mid-training checkpoints, for 12,531 points in all (the X corpus).

Within a study and a window of adjacent model sizes, we carve two training subsets of equal size:
a collinear one (CO), on few TPP ratios, and a non-collinear one (NC), spread over TPP. The
criterion calls a subset well conditioned (Regime B) when V_K >= tau_K and badly conditioned
(Regime A) otherwise; both quantities and the target condition number kappa_target are defined
in [`CRITERIA.md`](CRITERIA.md). We fit the law to each subset and score both on the same
held-out runs outside their TPP range. The protocol was fixed before any loss was read.

## Results

From `results/`, over 512 carving seeds, with 95% bootstrap intervals clustered by window:

| Quantity | Value | Source |
|---|---|---|
| Extra held-out error per tenfold V_K shortfall, within a study | 40% [24, 52] | `estimates_seeds512.csv`: E, `cell FE (PRIMARY)` |
| Same, across studies | 12% [5, 18] | E, `no fixed effect (pooled)` |
| Same, DataDecide (25 corpora) | 19% [4, 35] | X, `suite = datadecide` |
| Same, models 100M-1B / 1B and above | 42% [20, 58] / 28% [-9, 41] | E, `stratum ...` |
| Change in the effect per tenfold N | -14% [-40, 18] | E, `b1 Delta x logN` |
| Median ratio of V_K / tau_K, NC over CO, below 1B / at 1B and above | 5.8 [5.4, 6.9] / 3.7 [2.1, 5.6] | `vk_ratio.csv`, `vk_ratio_seeds.csv` |
| Ratio of those two medians, 1B and above over below 1B | 0.64 [0.2, 1.3] | `vk_ratio_seeds.csv` |

Where the criterion puts CO in Regime A and NC in Regime B, NC wins 59%, 61% and 76% of pairs at
kappa_target = 1e4, 1e5 and 1e6. In the large same-regime cells it wins 44-47%
(`results/regime_cells.csv`).

## Reproducing

Run from this folder. Outputs go to `work/` (set `TPP_PC_WORK` to move it).

```bash
cd camera_ready/public_checkpoints
uv run python get_runs.py                   # run tables from HuggingFace, or: fetch_data.py --expanded
for C in E X; do                            # 5-seed fits
  uv run python analysis.py --runs runs_expanded.csv --corpus $C \
      --screening screening_$C.csv --out results_$C.csv --workers "$(nproc)"
  uv run python margins.py --runs runs_expanded.csv --corpus $C \
      --results results_$C.csv --out margins_$C.csv
done
uv run python conditional.py --results results_E.csv --margins margins_E.csv --prefix conditionalE
# 512-seed enumeration: ~16 min (E) and ~2 h (X) on 480 cores
uv run python enumerate_seeds.py --corpus E --runs runs_expanded.csv --out results_E_seeds512.csv
uv run python enumerate_seeds.py --corpus X --runs runs_expanded.csv --out results_X_seeds512.csv.gz
uv run python estimate.py                   # the estimates; --skip-x without the X corpus
uv run python vk_ratio.py
```

The intervals, the amendment estimates and the appendix tables are then built by the scripts of
three subfolders. Each README lists its commands and what the appendix prints from each output.

| Path | Role |
|---|---|
| `get_runs.py`, `fetch_data.py` | download the two run tables published with the paper ([`leibnitz-lab/public_checkpoint_reanalysis`](https://huggingface.co/datasets/leibnitz-lab/public_checkpoint_reanalysis)), or rebuild them from the upstream releases |
| `analysis.py` | screening, size windows, holdout, CO and NC carving and fitting (laws, fitter, carving and V_K come from `src/tpp_analysis/`) |
| `margins.py` | the margin log10(V_K / tau_K) of every design, checked against the fits |
| `conditional.py` | the protocol's regressions and dose-response tables at 5 seeds |
| `enumerate_seeds.py` | the same fits over 512 carving seeds and alternative window constructions |
| `cluster_bootstrap.py` | fast window-clustered bootstrap, asserted equal to `conditional.py` |
| `estimate.py` | every estimate at 5 and at 512 seeds |
| `vk_ratio.py` | the median ratio of V_K / tau_K by size band |
| [`intervals/`](intervals/README.md) | the intervals of the margin ratio and of the regime test |
| [`amendments/`](amendments/README.md) | the estimates of the protocol's amendments and of the scale question |
| [`tables/`](tables/README.md) | the bodies of the appendix's five tables |
| `results/` | committed outputs: the E corpus at 5 seeds, seeds 0-7 of the 512-seed enumeration, screening logs, estimates and the table bodies in `results/tables/` |

What the tests check and what a rerun reproduces:
[Public-checkpoint tests and reruns](../../docs/PUBLIC_CHECKPOINTS_TESTS.md).
