# Checkpoint 17B — Paper to code

The manuscript is An and Tang, arXiv:2512.15802. The repository is `tiffanymtang/coMDS` at `0570fe242e249733fb49236762c4ef8ce82c295f` (8 October 2026, 6:17 AM Pacific). That commit is the current tip of `main`. The diff from the previously pinned commit to the tip is empty. The manuscript reproduction lives in `coMDS-manuscript/`. The package lives in `coMDS/`. Neither tree was edited.

## What the experiments run

`scripts/01_gaussian_simulation.R` and `scripts/02_swiss_roll_simulation.R` both call `set.seed(331)` and then the same 16 input methods and the same five consensus methods. Table A.1 and Table A.2 match those calls.

The 16 inputs, in order, are PCA (`rARPACK::svds`, two left singular vectors), classical MDS (`cmdscale`), non-metric MDS (`MASS::isoMDS`), Sammon (`MASS::sammon`), LLE (`lle::lle`, 20 neighbors, `reg = 2`), HLLE (`dimRed` 0.2.6, 20 neighbors), Isomap (20 neighbors), kernel PCA at `sigma` 0.01 and 0.001, Laplacian eigenmaps (`dimRed::embed(..., "LaplacianEigenmaps")`), UMAP at 30 and 50 neighbors (`uwot`, and the function also passes `min_dist = 0.01`, which is uwot's default), t-SNE at perplexity 30 and 50 through `dimRed`, and PHATE at 30 and 50 neighbors with `seed = 331`.

Consensus:

- CoMDS: `coMDS::coMDS` on Euclidean distances of the 16 embeddings, `ndim = 2`, `eps = 1e-6`, `itmax = 300`. The constraint argument is left at the default, `"indscal"`. Source weights and pair weights are left at the defaults (equal sources, unit pair weights). Initialization is the default, `"torgerson"`.
- LoCoMDS: the same optimizer settings on the grid `tau` in `{10, 5, 1, 0.5, 0.1, 0.05, 0.01, 0.005, 0.001}` and `percentile` in `{0.1, ..., 0.9}`. That is 81 fits. `furrr` runs them with `seed = TRUE`.
- Meta-Spec (kPCA) and Meta-Spec (UMAP): the ensemble distance in `methods-utils.R`, then a Gaussian kernel at the median distance, or `uwot::umap` with 30 neighbors.
- Multi-SNE: `multiSNE` at commit `19c14bec`, perplexity 30, `max_iter` equal to the CoMDS `itmax` (300).

## Distance normalization

`coMDS()` and `locoMDS()` divide each distance matrix by its leading singular value and set any negative entry to 0 (`normalize_distances`). The manuscript first calls `dist()` on each embedding and then lets the package normalize. Input embeddings are two-dimensional, so each view is a 2-d Euclidean distance, not a distance in the original data.

## LoCoMDS neighborhoods and tau

The neighborhood is the set of pairs whose distance is below the given percentile of the lower triangle (`quantile` on an object of class `dist`). Inside the neighborhood the pair weight is 1. Outside it is `1e-12`, not zero. The penalty scale is per view,

`t_m = (percentile / (1 - percentile)) * median(distances inside the neighborhood) * tau`,

with the coefficient set to 1 when the percentile is 1. That is `get_ts`. A pooled-median version, `get_t`, is present and commented out. The paper's formula is the per-view one.

Tuning does not use latent coordinates. `tune_locoMDS` computes adjusted LCMC between the original data matrix and each consensus embedding. The k grid is `1, 2, 5` and seven values on a log scale from 10 to `0.7 n`, which is the rule in Section 2.2. The selection code then keeps the k that is the plurality of the per-cell maximizing k, scores each `(tau, percentile)` by its best adjusted LCMC at k below that plurality, and walks that list until it finds an embedding that, after centering, scaling, and rounding to three decimals, has at least `0.01 n` distinct values on every axis. The plurality rule is in the paper. The rounded-distinct-points filter is in `fit_locomds` and is not stated in Section 2.2 or Appendix C.

## Optimizer defaults versus the manuscript

The package defaults are `itmax = 100`, `eps = 1e-6`, `weightlam = 0`, `init = "torgerson"`. The manuscript overrides only `itmax`, to 300. `weightlam` stays 0. CoMDS stops when the stress drop is below `eps * (sum of source weights) * n`. LoCoMDS uses the absolute stress change in that same comparison.

## Simulations

The Gaussian mixture is 150, 200, and 250 draws in three dimensions, means `(-3,-2,0)`, `(2,-4,1)`, `(0,6,6)`, base correlation `Sigma` as in Section 3.1, and `Sigma + Z Z^T` with `Z_ij ~ N(0, 0.5^2)`. The matrix is then `scale()`d. The script's `set.seed(331)` is the only seed. Total n is 600.

The Swiss roll uses `n = 1000`, `t` uniform on `(pi, 3.4 pi)`, height uniform on `(-1, 1)`, and `N(0, 0.1^2)` noise, then `scale()`. The function default is `t_max = 3.5 pi`. The script passes `3.4 * pi`, which is the interval in Section 3.2. The color is the latent `t`, not a cluster label.

## Where the released code and the paper differ

- Current CRAN `dimRed` 0.2.7 does not contain `LaplacianEigenmaps`. The lockfile pins 0.2.6, which does. The reproduction installs 0.2.6. The manuscript source was not changed.
- UMAP's `min_dist = 0.01` is written in the function and is also uwot's default, so Table A.1's "defaults unless specified" still holds.
- PHATE is called with `seed = 331`. Table A.1 does not mention that seed.
- The distinct-points screen after LCMC is code, not a formula in the paper.
- Non-neighbor pair weights are `1e-12` rather than a hard exclusion.
- `R` in the lockfile is 4.4.0. This machine has 4.3.3. Python in the lockfile is 3.9.19. PHATE ran under Python 3.12 with the pinned `phate==2.0.0`, `numpy==2.0.2`, and `scikit-learn==1.6.1`.
- `lle` 1.1 and `loe` 1.1 are archived on CRAN and were installed from the URLs in the lockfile. `loe` is required by `packages.R` and is not called by the simulation functions.

## What REDR has been calling

`redr/r/fit_consensus.R` calls the same package functions with `itmax = 300` and `eps = 1e-6`. For CoMDS, `weightlam` is 0 unless a pair-weight matrix is supplied, in which case it is `1e-6`. For LoCoMDS, `weightlam` is always `1e-6`. `tau = 0.1` and `percentile = 0.5` are the values in the package examples and in `comds_bridge.py`. They are one cell of the manuscript grid, not the tuned cell. REDR does not run the 16-method generator, Meta-Spec, or Multi-SNE, and it does not select `tau` by adjusted LCMC. `paper_views.py` rebuilds the simulations with NumPy's generator, uses `n = 400` and `t_max = 3.5 pi` for the Swiss roll, and omits PHATE, HLLE, Sammon, non-metric MDS, and Multi-SNE. Those are REDR choices. They are not the manuscript runs.
