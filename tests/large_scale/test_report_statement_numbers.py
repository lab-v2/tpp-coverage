"""The large-scale report cites the paper's formal statements by their camera-ready numbers.

Expected numbers are copied from the paper's camera-ready source (formal_analysis.tex), not
from this repo: Proposition 1 is the TPP-diversity threshold, Corollary 1 its ratio cases
(K = 2 gives R >= R_min), Proposition 2 the full-matrix conditioning law and Corollary 2 the
confidence-interval inflation. Proposition 1 makes V_K >= tau_K sufficient, to leading order;
its "iff" uses the smaller threshold tau_K / (1 + 1/kappa_target)^2.

Camera-ready source: src/sections/formal_analysis.tex lines 99, 144, 207 (Proposition 2: 220,
222, 227), 248 (Corollary 2: 259) and Theorem 1's regimes at 298, 310-316.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REPORT = (ROOT / "large_scale" / "report.tex").read_text()
FIGURES = (ROOT / "src" / "tpp_large_scale" / "figures.py").read_text()

# (pattern with one group capturing the cited number, expected number)
REPORT_CITATIONS = [
    (r"full-matrix conditioning law \(Prop\.~(\d)\)", "2"),
    (r"confidence-interval inflation corollary \(Cor\.~(\d)\)", "2"),
    (r"closed-form TPP-diversity threshold \(Prop\.~(\d)\)", "1"),
    (r"Prop\.~(\d): \$\\kappa\(J\^\\top J\)=\\Omega\(\\varepsilon\^\{-2\}\)\$", "2"),
    (r"Cor\.~(\d): \$\\mathrm\{CI\}\(A\)/\\mathrm\{CI\}\(\\psi\)", "2"),
    (r"\\subsection\{Prop\.~(\d) and Cor\.~\d: the \$\\varepsilon", "2"),
    (r"\\subsection\{Prop\.~(\d) and Cor\.~\d: the closed-form diversity threshold\}", "1"),
    (r"\\paragraph\{Conditioning \(Prop\.~(\d)\)\.\}", "2"),
]

FIGURE_TITLES = [
    (r'set_title\(r"Prop\. (\d): \$\\kappa_\{A,B\}', "2"),
    (r'set_title\(r"Cor\. (\d): CI inflation', "2"),
    (r'set_title\("Cor\. (\d): two-ray diversity threshold"\)', "1"),
]


@pytest.mark.parametrize(("pattern", "expected"), REPORT_CITATIONS)
def test_report_cites_camera_ready_numbers(pattern: str, expected: str) -> None:
    found = re.findall(pattern, REPORT)
    assert found == [expected], f"{pattern!r}: found {found}, the paper numbers it {expected}"


@pytest.mark.parametrize(("pattern", "expected"), FIGURE_TITLES)
def test_figure_titles_cite_camera_ready_numbers(pattern: str, expected: str) -> None:
    found = re.findall(pattern, FIGURES)
    assert found == [expected], f"{pattern!r}: found {found}, the paper numbers it {expected}"


# Proposition 2 and Corollary 2 are one-sided: lambda_min = O(eps^2), kappa(J^T J) = Omega(eps^-2),
# CI(A)/CI(psi) = Omega(eps^-1); Theta(eps^-2) holds only for the (A, B) block under its extra
# condition. A Theta claim for the full matrix, lambda_min or the CI ratio says more than the paper.
OVERCLAIMED_RATES = [
    r"J)=\Theta(\varepsilon^{2})",
    r"\kappa(J^\top J)=\Theta(\varepsilon^{-2})",
    r"\kappa=\Theta(\varepsilon^{-2})",
    r"\mathrm{CI}(\psi)=\Theta(\varepsilon^{-1})",
    r"inflates by $\Theta(\varepsilon^{-1})$",
    r"grows as $\Theta(\varepsilon^{-2})$",
]


@pytest.mark.parametrize("claim", OVERCLAIMED_RATES)
def test_report_states_the_rates_as_the_paper_bounds_them(claim: str) -> None:
    assert claim not in REPORT


def test_report_states_the_one_sided_rates() -> None:
    assert r"J)=O(\varepsilon^{2})" in REPORT
    assert r"\kappa(J^\top J)=\Omega(\varepsilon^{-2})" in REPORT
    assert r"\mathrm{CI}(\psi)=\Omega(\varepsilon^{-1})" in REPORT


# Theorem 1 names its regimes by the number of rays, not by V_K against tau_K.
def test_report_defines_regimes_as_theorem_1_does() -> None:
    flat = " ".join(REPORT.split())
    assert r"Regime~A ($V_K<\tau_K$" not in flat
    assert r"Regime~B ($V_K\ge\tau_K$" not in flat
    assert "places the design in the well-conditioned Regime~B" not in flat
    assert r"Regime~A (CO a single ray, $K=1$" in flat
    assert r"Regime~B ($K\ge2$ rays, CO's Jacobian of full rank" in flat


def test_report_does_not_state_the_threshold_as_an_iff() -> None:
    assert r"\iff\!V_K\ge\tau_K" not in REPORT
    assert "holds exactly when the TPP-diversity" not in REPORT
    assert r"\kappa_{\mathrm{target}}$ if and only if" not in REPORT


# Theorem 1's regimes are set by the number of ratios, so V_K = tau_K is Proposition 1's
# covered / under-covered threshold, never a regime boundary or a regime verdict.
def test_report_does_not_call_the_threshold_a_regime_boundary() -> None:
    flat = " ".join(REPORT.split())
    assert "Regime-A boundary" not in flat
    assert "Regime-B verdict" not in flat
    assert "under-covered" in flat
