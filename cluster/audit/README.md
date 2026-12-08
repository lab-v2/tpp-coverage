# Audit re-analyses of the WIKI300M runs

CO-versus-NC comparisons per model-size stratum, with the paper's own fitters
(`src/tpp_analysis`). They ran on 147 runs, taken before the queue finished, so every number in
`results/` is interim and none is in the paper. For final numbers, rerun the fits with
`WIKI300M_DIR` pointing at the metrics of the whole queue.

| Folder | Contents |
|---|---|
| [`fits/`](fits/README.md) | the fits; each reads `$WIKI300M_DIR/shared/training_metrics/` and writes one CSV to `$WIKI300M_DIR` |
| [`tables/`](tables/README.md) | win rates, confidence intervals and size contrasts computed from `results/` |
| `results/` | the CSVs the fits wrote |
