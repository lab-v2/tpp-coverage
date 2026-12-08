# WIKI300M stratum

`generate_tasks.py <queue dir>` writes the stratum's first 100 cells (`tasks/` and `manifest.tsv`,
longest first): 9 model sizes (6 training, 3 holdout-only) by 8 columns. The columns are 5
training and 3 test TPP ratios for CO, and 5 and 3 token budgets for NC. CO training (30 cells) is
budget-matched to NC training (30 cells), and one pooled holdout holds 40 cells.

`tasks/` is the queue that was trained, 468 cells: the first 100 as generated, then 368 that
densify each training design to 66 cells, add the 339.6M and 380.6M holdout rows, and repeat every
training cell with training seeds 43 and 44.

`arms_ready.py` exits 0 once both seed-42 training designs hold all 66 distinct cells.
