<!-- vague-words-allowed: robust (owner, 2026-11-24: the paper title) -->
<h1 align="center">Tokens-per-Parameter Coverage Is Critical for<br/>Robust LLM Scaling Law Extrapolation</h1>

<p align="center">
<a href="https://arxiv.org/abs/2605.08541"><img alt="arXiv" src="images/badges/rendered/arxiv.svg"></a>
<a href="https://lab-v2.github.io/tpp-coverage/"><img alt="Project page" src="images/badges/rendered/project-page.svg"></a>
<a href="https://neurips.cc/virtual/2026/loc/sydney/poster/149648"><img alt="NeurIPS 2026" src="images/badges/rendered/neurips.svg"></a>
<a href="https://huggingface.co/datasets/leibnitz-lab/colinear_scaling_models"><img alt="Data on HuggingFace" src="images/badges/rendered/huggingface.svg"></a>
<a href="LICENSE"><img alt="License: GPL-2.0" src="images/badges/rendered/license.svg"></a>
<br/>
<a href="https://www.python.org/"><img alt="Python 3.10" src="images/badges/rendered/python.svg"></a>
<a href="https://pytorch.org/"><img alt="PyTorch 2.5.1" src="images/badges/rendered/pytorch.svg"></a>
<a href="https://docs.astral.sh/uv/"><img alt="uv" src="images/badges/rendered/uv.svg"></a>
<a href="https://github.com/astral-sh/ruff"><img alt="Ruff" src="images/badges/rendered/ruff.svg"></a>
</p>

<p align="center">
<a href="https://krichelj.github.io/">Joshua Shay Kricheli</a>*, <a href="https://www.linkedin.com/in/alexander-lawrence-reid/">Alexander Lawrence Reid</a>*, <a href="https://soumajyoti.github.io">Soumajyoti Sarkar</a>, <a href="https://sites.google.com/view/gvenkata">Venkata Gandikota</a>, <a href="https://ecs.syracuse.edu/faculty-staff/paulo-shakarian">Paulo Shakarian</a><br/>
<sub>* equal contribution</sub>
</p>

---

## Paper

The code and data behind the NeurIPS 2026 paper
[_Tokens-per-Parameter Coverage Is Critical for Robust LLM Scaling Law Extrapolation_](https://arxiv.org/abs/2605.08541).

A scaling law predicts a model's loss from its parameter count N and its training tokens D. A
law fitted on small models is used to predict large ones. Whether the fit extrapolates depends on
the tokens-per-parameter (TPP) ratios D/N that the training runs cover:

| Collinear (CO) design | Non-collinear (NC) design |
| --- | --- |
| Grows N and D together, at a few TPP ratios | Spreads the same number of runs over TPP |
| The law's parameters are badly conditioned | The parameters are well conditioned |
| Extrapolates poorly | Wins 97.3% of the extrapolation comparisons |

We test this on about 1,900 trained models over five corpora and four scaling laws, and give a
criterion, computable before any training, that tells which designs are well conditioned.

## Quick start

[uv](https://docs.astral.sh/uv/) is the only tool needed. The commands below reproduce the
paper's tables and figures from the public data, without a GPU or a HuggingFace account:

```bash
git clone https://github.com/lab-v2/tpp-coverage.git && cd tpp-coverage
uv sync
uv run python src/tpp_analysis/download_and_extract.py --results-only
uv run python src/tpp_analysis/run_analysis.py all --data-dir extracted_losses/ --n-workers "$(nproc)"
uv run python src/tpp_analysis/generate_appendix_tables.py full_coverage_results/
uv run bash src/tpp_analysis/visualizations/run_appendix_figures.sh
uv run pytest -n auto   # the test suite
```

The data is on HuggingFace:
[`colinear_scaling_models`](https://huggingface.co/datasets/leibnitz-lab/colinear_scaling_models)
(metrics, checkpoints and outputs of every trained model) and
[`public_checkpoint_reanalysis`](https://huggingface.co/datasets/leibnitz-lab/public_checkpoint_reanalysis)
(run tables of the ten published studies reanalysed for the camera-ready version).

The [guides](docs/README.md) cover the full pipeline from training to figures, the command behind
each table and figure of the paper, and the
[behaviours that change a reproduced number](docs/KNOWN_BEHAVIOURS.md).

## Structure

<p align="center">
<img alt="The pipeline: download 5 corpora, generate the N x D grid and train 1,900 models on GPU; then extract losses, fit 4 scaling laws and make tables and figures on CPU. The public data on HuggingFace feeds the analysis and the camera-ready analyses." src="images/pipeline/pipeline.png" width="760">
</p>

| Folder | What it holds |
| --- | --- |
| [`src/`](src/README.md) | The Python packages: the paper's analysis, the trainer, the large-scale analysis |
| [`docs/`](docs/README.md) | The guides: downloading, training, analysis, figures, known behaviours |
| [`camera_ready/`](camera_ready/README.md) | The camera-ready analyses: 24 published designs classified, ten public releases reanalysed |
| [`large_scale/`](large_scale/README.md) | The paper's analysis rerun on an independent grid of 461 C4 runs up to 354M parameters |
| [`cluster/`](cluster/README.md) | A larger Wikipedia stratum (to 380.6M parameters) trained on the paper's protocol |
| [`slides/`](slides/README.md) | The five-minute NeurIPS 2026 talk |
| [`poster/`](poster/README.md) | The NeurIPS 2026 poster |
| [`website/`](website/README.md) | The [project page](https://lab-v2.github.io/tpp-coverage/) |
| [`tests/`](tests/README.md) | The pytest suite, one folder per component |
| `images/` | The logos, the badges and the pipeline diagram |

## Citing

```bibtex
@article{kricheli2026tpp,
  title         = {Tokens-per-Parameter Coverage Is Critical for Robust {LLM} Scaling Law Extrapolation},
  author        = {Kricheli, Joshua Shay and Reid, Alexander Lawrence and Sarkar, Soumajyoti and Gandikota, Venkata and Shakarian, Paulo},
  journal       = {arXiv preprint arXiv:2605.08541},
  year          = {2026},
  eprint        = {2605.08541},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2605.08541},
  note          = {Accepted to the 40th Conference on Neural Information Processing Systems (NeurIPS 2026)}
}
```

## Acknowledgments and license

This work was done at the Leibniz Lab, Department of Electrical Engineering and Computer
Science, Syracuse University. This research was funded by ARO grant W911NF-24-1-0007.
Separately, this work used resources at NCSA through allocation CIS230318 from the Advanced
Cyberinfrastructure Coordination Ecosystem: Services & Support (ACCESS) program
([Boerner et al., 2023](https://doi.org/10.1145/3569951.3597559)), which is supported by U.S.
National Science Foundation grants #2138259, #2138286, #2138307, #2137603, and #2138296.
Three AMD EPYC CPU chips, donated by AMD, were used for the experiments. This research was
supported in part through computational resources provided by Syracuse University (NSF award
ACI-1341006). The code is released under the GNU
General Public License v2 ([`LICENSE`](LICENSE)).

<p align="center">
  <a href="https://neurips.cc/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="images/neurips_dark.svg">
      <img alt="NeurIPS 2026" src="images/neurips.svg" height="60">
    </picture>
  </a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://instituteai.syracuse.edu/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="images/syracuse_ai_institute_dark.svg">
      <img alt="Syracuse University Institute for Artificial Intelligence" src="images/syracuse_ai_institute.svg" height="60">
    </picture>
  </a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://leibniz.syracuse.edu/"><img alt="Leibniz Lab" src="images/leibniz_lab.png" height="60"></a>
</p>
