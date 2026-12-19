"""The large-scale report cites the paper's formal statements by their camera-ready numbers.

Expected numbers are copied from the paper's camera-ready source (formal_analysis.tex), not
from this repo: Proposition 1 is the TPP-diversity threshold, Corollary 1 its ratio cases
(K = 2 gives R >= R_min), Proposition 2 the full-matrix conditioning law and Corollary 2 the
confidence-interval inflation. Proposition 1 makes V_K >= tau_K sufficient, to leading order;
its "iff" uses the smaller threshold tau_K / (1 + 1/kappa_target)^2.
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
    (r"Prop\.~(\d): \$\\kAB=\\Theta\(\\varepsilon\^\{-2\}\)\$", "2"),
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


def test_report_does_not_state_the_threshold_as_an_iff() -> None:
    assert r"\iff\!V_K\ge\tau_K" not in REPORT
    assert "holds exactly when the TPP-diversity" not in REPORT
    assert r"\kappa_{\mathrm{target}}$ if and only if" not in REPORT
