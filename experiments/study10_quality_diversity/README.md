# Quality by diversity

Hypothesis. A within-method 5% band beats unrestricted CoMDS only in specified cells, and loses when one method is homogeneously wrong.

Data. Planted perturbations of a square, \(n = 80\), 3 methods, 4 draws. Four replications, seeds 11000–11003. Not UMAP or t-SNE.

Factors. Quality `high`, `mostly_high`, `mixed`, `severe`, `shared`. Diversity `identical`, `moderate`, `complementary`, `harmful`. Primary score `informative`. A slice adds `weak`, `none`, and `misleading` scores. Oracle rows use latent error and are labeled.

Tolerance. Epsilon grid 0, 0.05, 0.25, 1, and infinity. Primary comparison at 0.05. Scale \(\max(|L^\star|, 10^{-8})\) inside each method.

Aggregation. Unrestricted CoMDS, trimmed CoMDS, Gibbs, method-balanced weights, the best draw, size-matched draws, Procrustes. LoCoMDS on the eleven cells named in the config.

Metrics. Balanced intrinsic triplet. Isometric triplet is secondary. 2000 triplets.

Command. `PYTHONPATH=redr python redr/scripts/run_quality_diversity.py`

Output. `results/checkpoint7/quality_diversity/`.

The confirmation and the Swiss-roll mechanism use separate scripts. See [`../README.md`](../README.md).
