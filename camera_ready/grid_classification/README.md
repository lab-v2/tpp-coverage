# Classifying published scaling-law designs

[README](../../README.md)

Numbering: the files here cite the submitted paper's "Prop. 2 / Eq. 5"; in the camera-ready
paper that threshold is Proposition 1, Eq. 2. Their "Regime A" and "Regime B" label a design by
V_K < tau_K or V_K >= tau_K; the paper's Theorem 1 names its regimes by the number of rays
(Regime A: K = 1; Regime B: K >= 2 with a full-rank Jacobian).

Which published scaling-law designs does the paper's criterion call well conditioned? A design is
the set of tokens-per-parameter ratios k = D/N its runs train at, for N parameters and D training
tokens. Proposition 2 calls a design with K distinct ratios well conditioned (Regime B) when
V_K >= tau_K, and badly conditioned (Regime A) otherwise. V_K is the variance of the values
k^(-beta), for beta the law's fitted data exponent. tau_K is a threshold set by K, the ratios and
a target condition number kappa_target. The selection rule was fixed before any design was
classified: [`CRITERIA.md`](CRITERIA.md).

## Result

At each paper's own fitted data exponent and kappa_target = 100:

- 206 candidates were screened, 32 fit a bivariate law L(N, D), and 24 have a recoverable ratio list.
- 11 designs pass (Regime B) and 13 fail (Regime A), 3 of them with a single ratio (K = 1).

## Limitations

Proposition 2 covers collinear designs, which train every size at every ratio. Six of the 24
designs are collinear, and all six fail. For the other 18, all 11 passes among them, the test is a
heuristic. With the weights of the proof, two passes become fails (gadre2024 and rosenfeld2019)
on the 17 designs whose runs can be rebuilt. The camera-ready table marks those two.

## Reproducing

```bash
uv run python camera_ready/grid_classification/classify.py                   # rewrites results.csv
uv run python camera_ready/grid_classification/classify.py --out check.csv   # writes elsewhere
```

`tests/camera_ready/test_grid_classification.py` reruns `classify.py` and requires `results.csv`
unchanged.

| File | Contents |
|---|---|
| `CRITERIA.md` | the protocol and its dated amendments |
| `candidates.csv` | all 206 candidates with the include or exclude decision and its reason |
| `designs.py` | the recovered design of each included paper: ratios, fitting protocol, exponent, provenance |
| `artifacts/*_k.txt` | run-level ratio lists rebuilt from released artifacts |
| `classify.py` | the classification; V_K, tau_K and the regime come from `src/tpp_analysis/subset_analysis/subset_analysis_bbox_seeded.py` |
| `exact_kappa.py` | the exact condition number of the (A, B) block for five designs whose (N, D) runs can be rebuilt, at each paper's exponents; `artifacts/hoffmann_besiroglu_runs.csv` holds the 245 digitised Hoffmann runs |
| `results.csv` | per design: K, ratios, exponent, V_K, tau_K and the verdicts |
