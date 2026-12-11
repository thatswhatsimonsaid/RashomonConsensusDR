# Checkpoint 17B — Olive oil

Section 4.1 and the olive panel of the Section 4.2 metrics. The data are the Zenodo `olive.RData`: 572 oils, 8 chemical measurements, already centered and scaled, nine regions. Counts: South-Apulia 206, Inland-Sardinia 65, Calabria 56, Umbria 51, East-Liguria 50, West-Liguria 50, Sicily 36, Coast-Sardinia 33, North-Apulia 25.

The functions, seed 331, 16 input methods, and 81-cell LoCoMDS grid are the ones in `scripts/03_real_data_application.R`. This cgroup had killed a five-worker Swiss-roll grid, and that grid was still running, so this run used two multisession workers. The optimizer does not draw random numbers under Torgerson initialization, so the worker count does not change the fit. Inputs through CoMDS finished in about six minutes. The LoCoMDS grid took about 77 minutes (5:39 PM to 6:56 PM Pacific). The Section 4.2 evaluation, including the random forest, then took about 17 minutes.

The saved fits and the evaluation table were written before a bookkeeping error in the driver. The error was `map_dbl(rf, ...)`, which resolved `rf` to a function rather than the column. It did not refit anything. Plots were written afterwards from the saved objects.

`caret` 7.1.0 and `pROC` 1.19.1 are newer than the lockfile's 7.0-1 and 1.19.0.1. `randomForest` 4.7.1.2 matches the lockfile. The random-forest column can move with caret. The triplet, Spearman, and LCMC columns do not use caret.

## Qualitative result

The manuscript's description of the inputs is recovered. PCA and both kernel PCA settings are diffuse regional clouds. t-SNE and UMAP pack the regions into tight groups, and the two UMAP settings do not draw the same picture. HLLE is a spike. The two farthest points are both West-Liguria; their distance from the coordinate median is about 0.70, and the next point is at 0.12.

CoMDS and LoCoMDS keep the regional clouds. They do not let the HLLE spike set the scale of the figure. One yellow point still sits apart from the LoCoMDS cloud, so the outlier is not deleted. Meta-Spec and Multi-SNE bend the oils into arcs, in the same way they bent the Gaussian clusters.

Along the line from the South-Apulia centroid to the West-Liguria centroid, Coast-Sardinia falls at 0.39 of the way in LoCoMDS and 0.85 of the way in CoMDS. Inland-Sardinia falls at 0.45 and 0.81. Both are between those two regions. In LoCoMDS, Coast-Sardinia is almost on the segment. That is the placement Section 4.1 describes.

LoCoMDS selected tau = 10 and percentile = 0.5, the same cell as the Gaussian mixture. It was already first by adjusted LCMC below the plurality neighborhood `k_prime = 63`, and every cell passed the distinct-points filter. Nine of 81 cells hit 300 iterations. The selected cell stopped at iteration 65. The REDR default, tau = 0.1 and percentile = 0.5, is second. Its stress is 0.298 against 0.280 for the selected cell, and its adjusted-LCMC score is 0.58998 against 0.59003. On this dataset the default is the neighbor of the selected cell, not a different regime.

The authors' gallery is `research/checkpoint17b/figures/olive_authors-1.png`.

## Section 4.2 metrics on olive oil

These are the authors' `evaluate_dr_methods` scores against the scaled 8-dimensional data. Triplet and Spearman use 100 replicates. Local LCMC is the mean of unadjusted LCMC at k = 2, 5, ..., 20. The random forest uses their 5-fold, 300-tree procedure.

| Method | Triplet | Spearman | Local LCMC | RF accuracy |
| --- | ---: | ---: | ---: | ---: |
| Non-metric MDS | 0.911 | 0.962 | 0.389 | 0.869 |
| Sammon | 0.890 | 0.927 | 0.354 | 0.845 |
| Classical MDS | 0.891 | 0.927 | 0.357 | 0.843 |
| Kernel PCA, sigma 0.001 | 0.890 | 0.926 | 0.357 | 0.845 |
| Kernel PCA, sigma 0.01 | 0.884 | 0.915 | 0.354 | 0.846 |
| PCA | 0.868 | 0.904 | 0.349 | 0.843 |
| LoCoMDS | 0.866 | 0.887 | 0.416 | 0.913 |
| PHATE, 50 neighbors | 0.783 | 0.709 | 0.332 | 0.900 |
| CoMDS | 0.780 | 0.676 | 0.405 | 0.905 |
| Meta-Spec kernel PCA | 0.771 | 0.688 | 0.344 | 0.896 |
| t-SNE, perplexity 50 | 0.766 | 0.672 | 0.636 | 0.951 |
| t-SNE, perplexity 30 | 0.762 | 0.675 | 0.657 | 0.954 |
| Multi-SNE | 0.753 | 0.601 | 0.456 | 0.925 |
| Meta-Spec UMAP | 0.736 | 0.622 | 0.406 | 0.917 |
| UMAP, 50 neighbors | 0.715 | 0.557 | 0.511 | 0.948 |
| UMAP, 30 neighbors | 0.691 | 0.487 | 0.534 | 0.950 |
| Laplacian eigenmaps | 0.694 | 0.555 | 0.277 | 0.888 |

LoCoMDS is the best consensus method on triplet accuracy and Spearman correlation, and it sits with the global methods. CoMDS is not near the top of those two global scores on this one dataset. t-SNE leads local LCMC and random-forest accuracy. The paper's claim that CoMDS and LoCoMDS are top or near the top on triplet and Spearman is a statement about nine datasets together. This checkpoint ran olive only. The full table is `research/checkpoint17b/archive/olive/evaluation_means.csv`.
