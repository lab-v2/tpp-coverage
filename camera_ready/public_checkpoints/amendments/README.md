# Amendment and scale estimates of the public-checkpoint appendix

[Reanalysis README](../README.md)

The scripts behind the appendix's *Protocol history* and *Scale* paragraphs and its Amendment-5
tables. They read the 512-seed tables from the work directory. Their committed outputs are in
[`../results/`](../results).

| Script | Output | What the appendix prints from it |
|---|---|---|
| `three_study_pooled.py` | `three_study_pooled.csv` | the estimate before Amendment 4, on Farseer, Chinchilla and Gadre et al. (753 runs): at 512 seeds, pooled 6% [-4%, 15%] and within a cell 33% [17%, 43%] |
| `amendment5_1b.py` | `amendment5_1b.csv` | every specification Amendment 5 fixes for windows centred at 1B and above: the estimator table and the window-construction table |
| `interaction_check.py` | `interaction_check.csv` | the size interaction's centre (630M on the five, 152M on the ten), and the effect there (38%) and one decade above (19% [-19%, 62%] at 6.3B) |

Run from the folder above. `amendment5_1b.py` also reads 128-seed fits of the alternative window
constructions, which the loop writes first (`--windows-dir none` skips them):

```bash
for V in V1 V2 V3 V4 V7; do
  uv run python enumerate_seeds.py --corpus E --runs runs_expanded.csv --construction $V \
      --seeds 128 --out results_E_win$V.csv
done
uv run python amendments/three_study_pooled.py
uv run python amendments/amendment5_1b.py        # ~20 min
uv run python amendments/interaction_check.py
```
