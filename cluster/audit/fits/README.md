# Audit fits

Each script fits the scaling laws on budget-matched CO and NC designs of the WIKI300M runs
(arguments: fit seeds, restarts). `wiki300m_paths.py` reads the run directory from `WIKI300M_DIR`.

| Script | Writes | Fit |
|---|---|---|
| `interim_experiment.py` | `rows.csv` | seed-paired CO/NC holdout RMSE, pooled and per size stratum |
| `split_holdout.py` | `split_rows.csv` | the same, scored on the pooled, collinear (`on_ray`) and non-collinear (`off_ray`) holdouts |
| `rerun_fixed.py` | `rows_fixed.csv` | extreme-preserving balancing of the two designs and a convergence filter on training SSE |
| `droppo_fix.py` | `droppo_fixed.csv` | Droppo-Elibol with its bounds scaled to the data |
| `droppo_published_check.py` | `droppo_published_check.csv` | the same rescaling on the paper's Wikipedia fit |
| `bbox_strata.py` | `bbox_strata.csv` | per stratum, with the paper's bounding-box NC selection |
| `cell_bootstrap.py` | (printed) | refits on trained cells resampled within each size row |
| `weighted_bootstrap.py` | (printed) | refits with random (Dirichlet) cell weights |
