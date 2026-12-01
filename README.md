# Rashomon Consensus Dimension Reduction (REDR)

REDR asks whether several near-optimal dimension-reduction embeddings can be combined into a consensus representation that is better, or more stable, than a single well-chosen embedding.

The project joins two lines of work. Sun, Huang, Parikh, and Rudin define a Rashomon set of dimension-reduction embeddings: many embeddings can fit a data set about equally well and still look different ([paper](https://arxiv.org/abs/2604.00485), [code](https://github.com/williamsyy/RashomonDR)). An and Tang aggregate several dimension-reduction views into one embedding with consensus multidimensional scaling, CoMDS, and a local variant, LoCoMDS ([paper](https://arxiv.org/html/2512.15802), [code](https://github.com/tiffanymtang/coMDS)). REDR builds a finite, method-specific Rashomon set from trained or classical embeddings and passes that set to the unmodified CoMDS package.

This repository is an exploratory research record. It is not a claim that the resulting consensus is a better dimension-reduction algorithm. Across the studies below, a strong single embedding selected by an unsupervised criterion often matches or beats the consensus, and a within-method loss threshold sometimes keeps a whole family of bad embeddings.

## Motivation

Dimension reduction is not unique. PCA, Isomap, t-SNE, UMAP, and PaCMAP optimize different objectives, and the same objective with a different neighborhood size or random seed need not return the same picture. A practitioner who sees two embeddings of one data set has no labels with which to decide which picture is the geometry and which is an artifact.

A Rashomon set, in the sense used here, is the collection of embeddings whose loss is close to the best loss found for that same objective. The hope is that structure shared by many near-optimal embeddings is more trustworthy than the idiosyncrasy of one run, and that CoMDS can extract that shared structure. CoMDS represents each embedding by its pairwise distances, rescales those distances, and finds one embedding whose distances stay close to all of them. LoCoMDS does the same for short distances only, so a few large or outlying distances have less influence.

Near-optimality is not the same as faithful geometry. An embedding can have a good native loss and still crush one intrinsic direction, invent clusters, or agree with other embeddings only because they all make the same mistake. A loss threshold cannot see an error that every near-best embedding shares, and losses from different algorithms are not on a common scale.

## Methodology

For one fixed objective, with native loss \(L\) and best observed loss \(L^\star\), the empirical Rashomon set at tolerance \(\epsilon\) is

\[
R_\epsilon = \{ Z : L(Z) \le L^\star + \epsilon \, s \}.
\]

The loss scale is \(s = \max(|L^\star|, 10^{-8})\). At \(\epsilon = 0.05\) this is a 5% band around the best loss of that objective. \(\epsilon = 0\) keeps numerical ties with the minimum. The set is the subset of the candidates that were actually trained. It is not an enumeration of every embedding inside a continuous Rashomon set.

Native losses are compared only inside one objective. UMAP with 15 neighbors and UMAP with 50 neighbors define different graphs. Their losses are not pooled. t-SNE’s KL divergence, PaCMAP’s terminal loss, and a contrastive loss are not pooled either. Isomap and PCA have no comparable native loss in this code. Each is a singleton and is kept.

After each objective has been filtered on its own loss, the retained embeddings are passed to CoMDS or LoCoMDS. Weights are either uniform, equal mass per method or per configuration, a within-group Gibbs tilt of the native loss, or a quality weight from a common observable such as trustworthiness. The weighting schemes are in `redr/redr/rashomon.py`. The R call is in `redr/r/fit_consensus.R` and does not modify the coMDS package.

Latent coordinates and class labels are used only to score finished embeddings. They are not inputs to training, membership, or weights, except in rows that are explicitly labeled oracle.

## Current findings

All ten checkpoints are exploratory unless a note says otherwise. The integration runs: Python trains or loads embeddings, writes them to the unmodified coMDS package, and reads a finite consensus embedding back.

1. The bridge works. On Iris, a Swiss roll, and a small MNIST subset, every consensus call returned a finite embedding. See [`redr/REPORT.md`](redr/REPORT.md).
2. Native loss does not track intrinsic geometry. On the Swiss roll a PaCMAP probe kept an embedding with worse trustworthiness than one it rejected.
3. Under controlled contamination, a within-method band can beat unrestricted CoMDS. On synthetic copies with a bad draw inside every method, the 5% band gained about 0.04 balanced triplet accuracy. Full-pool Gibbs weights matched that gain. See [`research/CHECKPOINT_7_REPORT.md`](research/CHECKPOINT_7_REPORT.md).
4. Quality weighting often matches or exceeds the band. In that same cell the band lost about 0.01 to Gibbs.
5. A method-specific threshold can amplify a systematically bad family. When one method was a consistent mis-pairing, the 5% band kept it and uniform CoMDS scored 0.530 against 0.933 for the unrestricted pool. Equal method weights on the same retained set scored 0.924.
6. Adequately trained pools have narrow within-objective loss variation. Three seeds of UMAP, InfoNCE, negative t-SNE, NCVis, and PaCMAP had native spans of at most 0.022, so the 5% band kept every embedding. See [`research/CHECKPOINT_8_REPORT.md`](research/CHECKPOINT_8_REPORT.md).
7. Changing the objective creates disagreement and has not improved recovery. On an S-curve, full-pool CoMDS scored 0.728 balanced triplet accuracy against 0.763 for a fixed-objective pool and 0.778 for one UMAP. See [`research/CHECKPOINT_9_REPORT.md`](research/CHECKPOINT_9_REPORT.md).
8. A strong single embedding usually wins. On the trained pools in Checkpoints 6, 8, and 9, full CoMDS was worse than the maximum-trustworthiness embedding in 9 of 10 balanced-triplet comparisons. Disagreement, loss span, and trustworthiness spread did not predict the remaining case. See [`research/CHECKPOINT_10_REPORT.md`](research/CHECKPOINT_10_REPORT.md).

The narrative across the ten checkpoints is [`research/RESEARCH_OVERVIEW.md`](research/RESEARCH_OVERVIEW.md). A claim-by-claim trace is [`research/CONSOLIDATED_FINDINGS.md`](research/CONSOLIDATED_FINDINGS.md).

## Installation

Tested on Ubuntu 24.04 with Python 3.12.3, R 4.3.3, scikit-learn 1.9.1, and torch 2.15.0+cpu. A C++ toolchain is required (`build-essential`, `python3-dev`, `r-base-dev`). The R packages used to compile coMDS are Rcpp, RcppArmadillo, dplyr, FNN, forcats, furrr, ggplot2, purrr, tibble, and tidyselect, plus `smacof` from CRAN. `redr/setup_vendor.sh` installs `smacof` if it is missing.

The quick start needs only the classical Python stack and coMDS. Parametric UMAP, InfoNCE, negative t-SNE, NCVis, and PaCMAP also need the pinned RashomonDR checkout.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "numpy>=1.26,<2.3" "scipy>=1.11" "scikit-learn>=1.3" \
  "matplotlib>=3.8" "pandas>=2.0" "pyyaml>=6"

# Parametric trainers. Skip these two lines for the quick start.
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r redr/requirements.txt

export R_LIBS_USER="${HOME}/R/x86_64-pc-linux-gnu-library/4.3"
mkdir -p "${R_LIBS_USER}"
bash redr/setup_vendor.sh
```

`setup_vendor.sh` clones [RashomonDR](https://github.com/williamsyy/RashomonDR) at `0ab277dd5c7d68651d9c647bf333dd1667480875` and [coMDS](https://github.com/tiffanymtang/coMDS) at `0570fe242e249733fb49236762c4ef8ce82c295f` into `redr/vendor/`, which is gitignored. It checks out those commits and refuses to continue if either tree has local source edits. Editable installs use `--no-deps`. PyKeOps is not installed. Training sets `use_keops=False` and builds neighbor graphs with Annoy. Nothing in either upstream repository is modified.

R does not search `R_LIBS_USER` unless that variable is set. Export it in the same shell that runs CoMDS. The pins are in [`redr/VENDOR.lock`](redr/VENDOR.lock).

## Quick start

The quick start checks the pipeline. It does not apply the native-loss Rashomon rule used in the studies.

Membership in `redr/scripts/quickstart.py` is \(1 - \text{trustworthiness}\) at 10 neighbors. That structural score can be compared across PCA, Isomap, and t-SNE. The Checkpoint 2–10 experiments do not use it for membership. Those experiments keep an embedding when its own training loss is within 5% of the best loss of the same objective, and they do not pool UMAP, PaCMAP, t-SNE, InfoNCE, or NCVis losses. A reader who wants the research criterion should start at [`docs/CODE_GUIDE.md`](docs/CODE_GUIDE.md) and [`experiments/README.md`](experiments/README.md), not at this script.

From the repository root, with the classical packages and coMDS installed:

```bash
export R_LIBS_USER="${HOME}/R/x86_64-pc-linux-gnu-library/4.3"
PYTHONPATH=redr python redr/scripts/quickstart.py
```

The script draws an 80-point S-curve, fits PCA, Isomap at two neighborhood sizes, and t-SNE, and adds one deliberately jittered PCA copy. It keeps an embedding when \(1 - \text{trustworthiness}\) is within 5% of the best value for that same method. Isomap at 8 neighbors and Isomap at 20 neighbors are separate objectives. CoMDS is then fit on the retained embeddings with equal method mass. On the tested run the structural band kept 4 of 5 embeddings, dropped `pca_jitter`, and returned stress 0.164. Outputs:

- `results/quickstart/candidates.csv`
- `results/quickstart/consensus.csv`
- `results/quickstart/comparison.png`

![S-curve quick start. n=80, one seed, colored by arc length. PCA, Isomap with 8 neighbors, t-SNE at perplexity 15, and their CoMDS consensus. Membership used 1 minus trustworthiness, not a native loss. One draw, not a study result.](results/quickstart/comparison.png)

This figure is one draw. The colors are arc length. The band that dropped the jittered PCA copy used trustworthiness. It is not a native-loss Rashomon result and it is not a replication.

A smaller check that only calls CoMDS and LoCoMDS on three random point clouds:

```bash
export R_LIBS_USER="${HOME}/R/x86_64-pc-linux-gnu-library/4.3"
PYTHONPATH=redr python redr/scripts/verify_bridge.py
```

The tested run printed `bridge ok` with CoMDS stress 0.320 and LoCoMDS stress 0.303.

## Reproducing the research

Commands, seeds, what was re-run for this consolidation, and what was not are in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). The simulation index is [`experiments/README.md`](experiments/README.md).

## Repository structure

| Path | Contents |
| --- | --- |
| [`redr/redr/`](redr/redr) | Python package: training, losses, membership, metrics, the R bridge |
| [`redr/r/fit_consensus.R`](redr/r/fit_consensus.R) | Unmodified call into the coMDS package |
| [`redr/scripts/`](redr/scripts) | Study runners and the quick start |
| [`redr/tests/`](redr/tests) | Unit tests, including the Python-to-R bridge |
| [`experiments/`](experiments) | Frozen study configurations |
| [`results/`](results) | Committed scores and figures. See the caching note in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for which coordinate files are stored |
| [`research/`](research) | Checkpoint reports, the overview, and the findings trace |
| [`docs/CODE_GUIDE.md`](docs/CODE_GUIDE.md) | Pipeline, data shapes, and where to change a method, a data set, or a metric |
| [`docs/METRICS.md`](docs/METRICS.md) | Definitions checked against the implementation |
| [`docs/SIMULATIONS_EXPLAINED.md`](docs/SIMULATIONS_EXPLAINED.md) | What each synthetic generator is designed to test |
| [`redr/VENDOR.lock`](redr/VENDOR.lock) | Pinned upstream commits |

Checkpoint 1 and 2 reports live in [`redr/REPORT.md`](redr/REPORT.md) and [`redr/CHECKPOINT_2_REPORT.md`](redr/CHECKPOINT_2_REPORT.md). Checkpoints 3–10 are under [`research/`](research).

## Research limitations

The candidate sets are finite samples. A 5% band describes those samples. It does not describe every embedding that could have been trained.

On trained UMAP, InfoNCE, negative t-SNE, NCVis, and PaCMAP, seeds of one objective agree, so the band is inactive or drops one or two seeds. Heterogeneous objectives disagree, and that disagreement has not produced a consensus gain over the best single embedding. Planted complementary views do produce a gain, and the same amount of disagreement in a planted bad family produces a loss. No observable in the stored tables separates those two situations without using the latent coordinates.

Trustworthiness selects locally faithful embeddings. On the S-curve and Swiss roll those embeddings preserve the long direction and lose the short one. Consensus of them does not recover the short direction. Details and the unfavorable numbers are in [`research/NEGATIVE_RESULTS.md`](research/NEGATIVE_RESULTS.md).

## License

Original code and text in this repository are under the MIT License in [`LICENSE`](LICENSE), copyright 2026 Simon. That license does not replace the licenses of the two upstream projects. `setup_vendor.sh` clones them and does not modify them:

- coMDS is MIT, copyright 2024 Bingxue-An, at the commit in [`redr/VENDOR.lock`](redr/VENDOR.lock). Its authors have not contributed to this repository.
- RashomonDR is MIT, copyright 2025 Authors, at the commit in the same lock file.

## References

Sun, Y., Huang, H., Parikh, G. R., and Rudin, C. The Rashomon Effect for Visualizing High-Dimensional Data. AISTATS 2026. [arXiv:2604.00485](https://arxiv.org/abs/2604.00485). Code: [williamsyy/RashomonDR](https://github.com/williamsyy/RashomonDR).

An, B., and Tang, T. Consensus Dimension Reduction via Multi-View Learning. [arXiv:2512.15802](https://arxiv.org/html/2512.15802). Code: [tiffanymtang/coMDS](https://github.com/tiffanymtang/coMDS). The coMDS package is used unmodified. Its authors have not contributed to this repository, and nothing here is an endorsement.

Venna, J., and Kaski, S. Local multidimensional scaling. Neural Networks, 2006. Trustworthiness and continuity follow that construction. This code calls scikit-learn’s `trustworthiness` and implements continuity in `redr/redr/metrics.py`.

Chen, L., and Buja, A. Local multidimensional scaling for nonlinear dimension reduction, graph drawing, and proximity analysis. Journal of the American Statistical Association, 2009. Adjusted LCMC is implemented as neighborhood preservation minus \(k/(n-1)\).

Espadoto, M., Martins, R. M., Kerren, A., Hirata, N. S. T., and Telea, A. C. Toward a quantitative survey of dimension reduction techniques. IEEE TVCG, 2019. Cited as the broad comparison in which no method wins every metric. It is not a dependency of this code.

Nylund, K., Correll, M., and Padilla, L. Visualizing Uncertainty in Non-linear Projections with Ensembles. arXiv:2608.14513, 2026. Their median of repeated UMAP runs is a related ensemble, not the method used here.
