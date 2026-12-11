# Checkpoint 17B — Gaussian mixture

Section 3.1 and Figure 3 of An and Tang, arXiv:2512.15802. The run is the unmodified `coMDS-manuscript/scripts/01_gaussian_simulation.R` at commit `0570fe242e249733fb49236762c4ef8ce82c295f`, seed 331, `eps = 1e-6`, `itmax = 300`, five multisession workers. It finished with exit 0. `Gaussian.rds` was written at 4:00 PM Pacific on 10 December 2026 and the log ends at 4:53 PM Pacific. Wall time is about 54 minutes.

## Qualitative result

The manuscript's main picture is recovered.

Clusters 1 and 2 sit next to each other and cluster 3 sits apart, which is the geometry Section 3.1 describes. PCA, classical MDS, and kernel PCA keep diffuse blobs. t-SNE and UMAP pack the same clusters into tight, differently shaped groups. UMAP with 30 neighbors has exactly one point whose nearest neighbor is a different cluster: index 207, label 2, nearest neighbor label 1. That is the stray point the caption describes. HLLE collapses the clusters onto lines, PHATE draws curved streaks, and Laplacian eigenmaps draws a spike.

CoMDS and LoCoMDS keep three Gaussian-shaped clusters. The green cluster (label 3) is round and separated. Labels 1 and 2 stay elongated and adjacent, as they are in PCA. Meta-Spec kernel PCA bends labels 1 and 2 into a crescent. Meta-Spec UMAP makes one cluster a ring. Multi-SNE bends labels 1 and 2 into a curve and turns label 3 into a ring. Those are the artificial structures the paper attributes to the other consensus methods.

The gallery from the authors' plotting code is `research/checkpoint17b/figures/gaussian_authors_gallery.png`. The same embeddings with a shared legend are `research/checkpoint17b/figures/gaussian_main.png`.

## LoCoMDS hyperparameters

The grid is 9 values of tau by 9 percentiles, 81 fits. `tune_locoMDS` uses neighborhood sizes 1, 2, 5, 10, 19, 35, 65, 121, 225, and 420. The plurality of the per-cell maximizing k is `k_prime = 65`. The cell with the best adjusted LCMC at some k below 65 is tau = 10, percentile = 0.5. Its stress is 0.177 and it stopped at iteration 211. After centering, scaling, and rounding to three decimals it has at least 524 distinct values on each axis. The distinct-points filter, which is in `fit_locomds` and not in Section 2.2, did not change the choice: this cell was already first. Eight cells failed that filter, all at percentile 0.1 except the smallest tau values, and one cell hit the iteration limit of 300.

tau = 10 is the largest value on the grid, so the selected embedding is the most global one. It looks like CoMDS. The REDR default, tau = 0.1 and percentile = 0.5, is twelfth by the same ranking. Its stress is 0.202 and it stopped at iteration 224. On this dataset it also shows three Gaussian blobs. The authors' selection is not what produces the Gaussian finding. Both ends of the grid do. The side-by-side is `research/checkpoint17b/figures/gaussian_tau_compare.png`. The full ranking is `research/checkpoint17b/archive/gaussian/locomds_tuning.csv`.

## Authors' metrics on this simulation

The simulation script does not call the evaluation functions. Those functions are what Section 4.2 uses on the real datasets. Applied here, with seed 331 and 100 replicates, they compare each embedding to the scaled 3-dimensional data, not to the cluster labels. Random forests were not run. Local LCMC is the mean of unadjusted LCMC at k = 2, 5, 8, 11, 14, 17, 20.

| Method | Triplet | Spearman | Local LCMC |
| --- | ---: | ---: | ---: |
| Non-metric MDS | 0.969 | 0.994 | 0.591 |
| Kernel PCA, sigma 0.001 | 0.968 | 0.992 | 0.562 |
| Classical MDS | 0.967 | 0.992 | 0.562 |
| Kernel PCA, sigma 0.01 | 0.966 | 0.991 | 0.561 |
| Sammon | 0.964 | 0.993 | 0.624 |
| LoCoMDS | 0.937 | 0.976 | 0.601 |
| CoMDS | 0.926 | 0.967 | 0.585 |
| PCA | 0.923 | 0.964 | 0.551 |
| t-SNE, perplexity 50 | 0.891 | 0.921 | 0.691 |
| UMAP, 30 neighbors | 0.889 | 0.910 | 0.619 |
| Meta-Spec UMAP | 0.858 | 0.837 | 0.523 |
| Meta-Spec kernel PCA | 0.850 | 0.849 | 0.439 |
| HLLE | 0.849 | 0.855 | 0.327 |
| Multi-SNE | 0.831 | 0.844 | 0.558 |
| PHATE, 30 neighbors | 0.824 | 0.797 | 0.372 |
| t-SNE, perplexity 30 | 0.817 | 0.827 | 0.711 |
| UMAP, 50 neighbors | 0.817 | 0.800 | 0.607 |
| Laplacian eigenmaps | 0.766 | 0.751 | 0.277 |

Among the five consensus methods, LoCoMDS is first on all three scores and CoMDS is second. The global linear and kernel methods score higher on triplet accuracy and Spearman correlation, which is what a faithful embedding of three overlapping Gaussians should do. t-SNE at perplexity 30 has the highest local LCMC and a much lower global triplet. That split matches the picture: tight neighborhoods, distorted global shape. The full-precision table is `research/checkpoint17b/archive/gaussian/authors_eval.csv`.

A 15-nearest-neighbor label purity, computed only as a check on the picture, is 0.95 for PCA, 1.00 for t-SNE at perplexity 30, 0.99 for UMAP at 30 neighbors, 0.97 for CoMDS, and 0.98 for LoCoMDS. Purity does not see the crescents and rings. The figures do.
