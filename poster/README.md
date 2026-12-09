# poster

The NeurIPS 2026 poster: 140 cm wide and 90 cm high, the NeurIPS maximum. The source is
`tpp_neurips2026_poster.tex`, and the built `tpp_neurips2026_poster.pdf` is committed beside it.

## Build

| Command | Result |
|---|---|
| `make` | Builds the PDF with `latexmk -xelatex` into `build/`, copies it beside the source, updates `build_stamp.txt` and renders both PNGs |
| `make png` | Renders the virtual poster (4480 x 2880 px) and the thumbnail (320 x 206 px) into `build/`, within the NeurIPS limits |
| `make clean` | Removes `build/` |

Needs `latexmk`, `xelatex`, poppler's `pdftoppm` and `uv`. The logos come from `../images/`, and
the QR code points at the project page.

## Contents

| Path | Holds |
|---|---|
| `theme/` | The [gemini](https://github.com/anishathalye/gemini) beamerposter theme with its MIT licence; one local change, the inset rules |
| `figures/` | The paper's Figure 1 (a), the loss surface, and Figure 1 (c), the isoFLOP curves (loss at a fixed compute budget), for the Kaplan law on RedPajama, first epoch |
| `build_stamp.txt` | The PDF's SHA-256, its overfull `\vbox` count and the PNG sizes, read by `tests/poster/` |

## Figures

The two figures are poster renders from the paper's own code and released data, set at scale
1.00. Regenerate them from the repository root:

```bash
TPP_DATA_ROOT=<released data root> FIG1_STYLE=poster FIG1_TEXT_SCALE=0.45 \
  uv run python src/tpp_analysis/visualizations/figure1_panels.py
```

Copy the two panels from `full_coverage_results/figures/` into `figures/`, and update their
SHA-256 in `tests/poster/test_poster.py`.

The poster's isoFLOP panel is zoomed out from the paper's: $N$ from $3 \times 10^6$ to
$3 \times 10^8$ (the paper stops at $10^8$), and the loss axis reaches 2.2 above the highest
holdout loss (the paper: 1.6). `FIG1_ISO_XLO`, `FIG1_ISO_XHI`, `FIG1_ISO_YLO` and `FIG1_ISO_YHI`
override these limits.

## Layout

Every element is placed with `textpos` on a grid in cm; the offsets sit at the top of the `.tex`.
All text is Latin Modern, and every font is embedded.

| Item | Value |
|---|---|
| Margins | 3.00 cm on every side |
| Columns | Three, 43.333 cm wide with 2.00 cm gutters: theory, evidence (the two figures), results |
| Type scale | 90 pt title; 44 pt block titles, authors and displays; 30 pt body and tables; 24 pt captions and footer |

## Content sources

The Chinchilla law is shown in its general form $L(N, D)$ above the form at $D = kN$. The collinear
training ratios (12 values from 1 to 5) and the holdout ratios (6, 6.2, 6.5, 6.7, 7) are the sets
$\mathcal{K}_{\mathrm{train}}$ and $\mathcal{K}_{\mathrm{test}}$ of the paper's experiment section.

## Tests

`uv run pytest tests/poster` checks the committed PDF, and each check also fails a planted defect.

- `test_poster.py`: page size, fonts, logos, QR code, title and authors against `CITATION.cff`,
  the 800-word limit, the pinned figures, overlapping text, and the PNGs.
- `test_grid.py`: the layout measured on the PDF, such as card edges, gaps, rules and the type scale.
- `test_figure_collisions.py`: the figure checker in `figure_collisions.py` refuses touching
  labels and a line drawn through a label.
