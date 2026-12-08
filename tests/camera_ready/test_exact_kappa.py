"""The exact kappa_AB of the published designs on the poster, recomputed from their run lists."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
GC = REPO / "camera_ready" / "grid_classification"
sys.path.insert(0, str(GC))

import exact_kappa  # noqa: E402

# Poster row label, K, V_K / tau_K and exact kappa_AB as the poster prints them.
POSTER = {
    "sardana2023": ("Sardana et al.\\ (2025)", 12, "1.70", "642"),
    "bhagia2025": ("Bhagia et al.\\ (2025)", 4, "0.47", "287"),
    "kumar2024": ("Kumar et al.\\ (2025)", 14, "0.83", "219"),
    "gadre2024": ("Gadre et al.\\ (2025)", 2, "1.06", "106"),
    "besiroglu2024": ("Besiroglu et al.\\ (2024)", 151, "8.52", "56"),
    "hoffmann2022": ("Hoffmann et al.\\ (2022)", 151, "5.55", "17"),
}


def test_poster_rows_are_the_computed_values() -> None:
    kappas = exact_kappa.exact_kappas()
    results = pd.read_csv(GC / "results.csv").set_index("key")
    tex = (REPO / "poster" / "tpp_neurips2026_poster.tex").read_text()
    assert set(kappas) == set(POSTER)
    for key, (label, k, margin, kappa) in POSTER.items():
        row = results.loc[key]
        assert int(row["K"]) == k
        assert f"{row['V_K_own_beta'] / row['tau_K_own_beta']:.2f}" == margin
        assert f"{kappas[key]:.0f}" == kappa
        printed = re.search(
            re.escape(label) + r" & (\d+) & (?:\\textbf\{)?([\d.]+)\}? & (\d+) ", tex
        )
        assert printed and printed.groups() == (str(k), margin, kappa), key


def test_rows_are_sorted_by_kappa() -> None:
    values = [int(v[3]) for v in POSTER.values()]
    assert values == sorted(values, reverse=True)


def test_kappa_formula_against_an_eigen_decomposition() -> None:
    import numpy as np

    runs = exact_kappa.RUNS["gadre2024"]
    cols = np.array([[n**-0.242, d**-0.242] for n, d in runs])
    eig = np.linalg.eigvalsh(cols.T @ cols)
    assert exact_kappa.pair_kappa(runs, 0.242, 0.242) == pytest.approx(eig[1] / eig[0], rel=1e-9)


def test_a_wider_design_has_a_smaller_kappa() -> None:
    """The check can fail: one ratio is near singular, two far apart are not."""
    sizes = (1e7, 1e8, 1e9)
    one = [(n, 20 * n) for n in sizes]
    two = one + [(n, 2000 * n) for n in sizes]
    assert exact_kappa.pair_kappa(one, 0.34, 0.28) > 10 * exact_kappa.pair_kappa(two, 0.34, 0.28)
