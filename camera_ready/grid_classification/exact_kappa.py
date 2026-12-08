"""Exact condition number of the scale pair (A, B) for published designs whose runs are known.

For a design with runs (N_i, D_i) and a Chinchilla-form law L = A N^-alpha + B D^-beta + E, the
(A, B) block of J^T J is the Gram matrix of the columns N_i^-alpha and D_i^-beta. kappa_AB is its
largest eigenvalue over its smallest. This is the exact value at the paper's own exponents; the
threshold V_K >= tau_K of `classify.py` is its leading-order screen.

Only designs with a rebuildable run list and a Chinchilla-form fit are here; Tao et al. add a
vocabulary term to that form, and the pair is their N and D terms. Muennighoff et al.
release ratios without sizes, Magnusson et al. do not itemise their 14 sizes, and Kaplan et al.
fit another form, so they have no row. Sardana et al. is left out on the owner's decision
(2026-12-08): its pooled fit drifts with the ratio range, which that paper reads as the form
not holding.

    uv run python camera_ready/grid_classification/exact_kappa.py
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from designs import DESIGNS

HERE = Path(__file__).parent
BETA = {d.key: d.beta_eff.value for d in DESIGNS}


# ==== Run lists: (N parameters, D tokens) =====================================


def _cross(sizes: tuple[float, ...], tokens: tuple[float, ...]) -> list[tuple[float, float]]:
    return [(n, d) for n in sizes for d in tokens]


def _rays(by_size: dict[float, tuple[float, ...]]) -> list[tuple[float, float]]:
    return [(n, k * n) for n, ratios in by_size.items() for k in ratios]


def _hoffmann() -> list[tuple[float, float]]:
    """Besiroglu et al.'s digitisation of Hoffmann et al.'s Figure 4: 245 of about 400 runs."""
    with open(HERE / "artifacts" / "hoffmann_besiroglu_runs.csv") as f:
        return [(float(r["N"]), float(r["D"])) for r in csv.DictReader(f)]


BHAGIA_SIZES = (190e6, 370e6, 760e6, 1.3e9)

RUNS: dict[str, list[tuple[float, float]]] = {
    "hoffmann2022": _hoffmann(),
    "besiroglu2024": _hoffmann(),
    "kumar2024": _cross((3e7, 6e7, 1.1e8, 2.2e8), (1.5e9, 3e9, 6e9, 1.3e10, 2.6e10)),
    "bhagia2025": _rays(dict.fromkeys(BHAGIA_SIZES, (20, 40, 100, 200))),
    # Tao et al.: N is non-vocabulary parameters and D training characters (their Table 4).
    "tao2024": [
        (3.3e7, 4.3e9),
        (8.5e7, 1.11e10),
        (1.51e8, 1.96e10),
        (3.02e8, 4.30e10),
        (6.31e8, 1.016e11),
        (1.13e9, 2.013e11),
    ],
    "gadre2024": [(11e6, 220e6), (79e6, 1580e6), (154e6, 3080e6), (411e6, 8220e6), (11e6, 3520e6)],
}

# Model-side exponent of each classified fit, from the source designs.py cites for its beta.
ALPHA = {
    "hoffmann2022": 0.3392,
    "besiroglu2024": 0.3478,
    "kumar2024": 0.4965,  # tied to beta
    "bhagia2025": 0.23,
    "gadre2024": 0.242,  # tied to beta
    "tao2024": 0.447,  # alpha_1, tied to beta; the vocabulary term is left out of the pair
}


# ==== The condition number ====================================================


def pair_kappa(runs: list[tuple[float, float]], alpha: float, beta: float) -> float:
    """lambda_max / lambda_min of the Gram matrix of the columns N^-alpha and D^-beta."""
    g11 = g12 = g22 = 0.0
    for n, d in runs:
        x, y = n**-alpha, d**-beta
        g11, g12, g22 = g11 + x * x, g12 + x * y, g22 + y * y
    trace, det = g11 + g22, g11 * g22 - g12 * g12
    root = math.sqrt(trace * trace - 4 * det)
    return (trace + root) / (trace - root)


def exact_kappas() -> dict[str, float]:
    return {key: pair_kappa(runs, ALPHA[key], BETA[key]) for key, runs in RUNS.items()}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    for key, kappa in sorted(exact_kappas().items(), key=lambda kv: -kv[1]):
        print(
            f"{key:16s} runs {len(RUNS[key]):4d}  alpha {ALPHA[key]:.4g}  beta {BETA[key]:.4g}"
            f"  kappa_AB {kappa:8.1f}"
        )
