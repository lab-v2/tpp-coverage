# website

The project page, published at <https://lab-v2.github.io/tpp-coverage/> by
`.github/workflows/pages.yml`. The workflow adds the logos from `../images/`, the poster PDF from
`../poster/` and the slides PDF from `../slides/`.

`index.html` is the page. `static/images/01_convergence_Red_Pajama_Kaplan_First.png` is the one
paper figure it shows; the deck shows the PDF of the same name in `../slides/figures/`.
`uv run pytest tests/website` checks the page against the slides.
