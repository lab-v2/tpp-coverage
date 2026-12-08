# slides

The five-minute NeurIPS 2026 talk (Beamer, 16:9). The source is `tpp_neurips2026_slides.tex`,
and the built `tpp_neurips2026_slides.pdf` is committed beside it.

| Command | Result |
|---|---|
| `make` | Builds the PDF with `latexmk` into `build/` and copies it beside the source |
| `make check` | Builds the deck; given `PDF_WIDOWS=<checker.py>`, also runs that layout checker on it (the repository ships none) |
| `make clean` | Removes `build/` |

Needs `latexmk` and `uv`. The logos come from `../images/`, and the QR code points at the project
page. `figures/` holds the one paper figure the deck shows,
`01_convergence_Red_Pajama_Kaplan_First.pdf`: holdout $R^2$, the coefficient of determination,
against the share of tokens-per-parameter levels, for the Kaplan law on RedPajama.
