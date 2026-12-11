# Checkpoint 17D — aggregation methods

Every method below is applied unchanged to each candidate subset. Uniform source weights are used unless the method's own definition computes weights. The ambient Swiss-roll matrix is used only where the third column says so. The 24 PaCMAP embeddings are the Checkpoint 17C archive and are not retrained.

| method | what it reads | uses ambient X |
| --- | --- | --- |
| Sun graph refit | candidate coordinates, to score edges, then retrains on X | yes |
| CoMDS | Euclidean distances of the candidates | no |
| LoCoMDS fit | those same distances | no |
| LoCoMDS selection | adjusted LCMC of each cell against X | yes |
| generalized Procrustes | candidate coordinates | no |
| one-shot Procrustes | candidate coordinates | no |
| averaged-distance MDS | candidate distances | no |
| mean-affinity spectral | candidate neighborhoods | no |
| Meta-Spec | candidate coordinates | no |
| Multi-SNE | candidate coordinates | no |
| concatenation PCA | candidate coordinates | no |

One-shot Procrustes is not item 4 of the inventory. It is reported separately so it is not confused with the iterative mean.

## Sun

The released cutoff pipeline is the Checkpoint 17C refit on the six embeddings with alignment weight at most 0.01. Every other subset, including the six loss-selected embeddings, is a matched-pool adaptation: `experiment_2.py` scoring and the PaCMAP refit, with the member list supplied explicitly. The neighbor graph is seed 2's 50-neighbor PaCMAP graph, because the released loop keeps the last seed. The refit uses `label_weight = 0`, zero supervision, 450 epochs, and seeds 0, 1, and 2. The reported score is the mean of those three seeds. The gallery shows seed 0.

## CoMDS and LoCoMDS

Manuscript `fit_comds` and `fit_locomds`, `itmax = 300`, `eps = 1e-6`, INDSCAL, package `weightlam` 0. Tuned LoCoMDS reruns the 81-cell grid and the adjusted-LCMC walk on each subset. The historical fixed cell is tau 0.1, percentile 0.5, on every subset. A second fixed cell, tau 10 and percentile 0.4, is the cell Checkpoint 17C selected on the loss subset. It is applied unchanged elsewhere and is not the unrestricted baseline. Two multisession workers. Warnings are written to `warnings.txt`. Cells with `niter >= 300` are counted.

The epsilon-0.05 CoMDS fit, tuned LoCoMDS fit, and historical-cell fit are the Checkpoint 17C archives. On that subset the pilot cell and the tuned cell are the same embedding.

## Procrustes

Both versions center each view and divide by its root-mean-square norm. `scipy.linalg.orthogonal_procrustes` allows reflections.

One-shot is `weighted_mean` with uniform weights. Every view is aligned once to the first view and then averaged. There is no second pass.

Generalized Procrustes realigns the original scaled views to the current mean and replaces the mean by the uniform average, rescaled to root-mean-square norm 1. It stops when the root-mean-square change of the mean falls below `1e-8`, or at 100 iterations. The iteration count and the last change are stored.

## Averaged-distance MDS

For each view, Euclidean distances are divided by the mean of the off-diagonal entries. The normalized matrices are averaged with equal weight, symmetrized, and embedded by classical MDS: double centering, eigenvalues below zero clipped, two components. There is no SMACOF step and no random initialization.

## Mean-affinity spectral embedding

For each view, corrected `knn_indices` supplies 10 neighbors. The bandwidth is the median distance to the 10th neighbor. Directed affinity is `exp(-d^2 / (2 sigma^2))` on those neighbors and 0 elsewhere, including the diagonal. Symmetrization is `(A + A.T) / 2`. The view affinities are then averaged with equal weight.

The graph operator is the symmetric normalized Laplacian `I - D^{-1/2} A D^{-1/2}`. A zero degree leaves that point out of the inverse square root. Connected components of the positive affinity are counted with `scipy.sparse.csgraph.connected_components`. Eigenvalues at most `1e-8` are the null space of a disconnected graph and are not used as coordinates. The embedding is the two eigenvectors of the next-smallest eigenvalues. If fewer than two such eigenvectors exist, the method is recorded as failed. A graph with several components still returns an embedding, and the component count is stored in the record.

## Meta-Spec and Multi-SNE

`fit_metaspec` and `fit_multisne` are the manuscript functions. Meta-Spec returns kernel PCA, skipping the leading eigenvector and scaling by the eigenvalue, and UMAP of the ensemble distance with 30 neighbors. `set.seed(331)` is called immediately before each fit because the manuscript call does not pass a seed. Multi-SNE uses perplexity 30 and `max_iter = 300`, the Swiss-roll script's settings. Neither function reads the ambient Swiss roll. The ensemble distance is the manuscript path with `original_data` left missing, so the weights are the leading eigenvectors of the candidate-to-candidate cosine matrix, not a comparison with X.

## Concatenation PCA

Each view is centered and scaled to root-mean-square norm 1. The views are concatenated into an `n` by `2m` matrix. `sklearn.decomposition.PCA` with the full SVD returns two components. That PCA centers the concatenated matrix again. The explained-variance ratios are stored.

## Subsets and budget

`unrestricted` is all 24 embeddings, in `candidate_order.txt` order. `rashomon` is the six epsilon-0.05 members. `cutoff` is the six weight-at-most-0.01 members. Ten random subsets of six are drawn with NumPy generator 17017 and then sorted into candidate-order. Draws 0, 1, and 2 are shared by every method. Draws 3 through 9 are added only when one six-embedding fit of that method finishes in under 60 seconds. Tuned LoCoMDS stays on the three shared draws even if a single cell is fast, because the grid is the expensive object.

## Randomness

Python aggregators are deterministic given the member list. CoMDS and LoCoMDS use Torgerson initialization. Meta-Spec UMAP and Multi-SNE follow the manuscript after `set.seed(331)`. The manuscript does not pass a seed into `uwot::umap`. This driver does not add one. Sun refits use seeds 0, 1, and 2.

## Driver notes from the archived run

`fit_locomds` sets `min_distinct_pts` from `nrow(dist) * 0.01`. In this R session `nrow` on a `dist` object is `NULL`, and `NULL * 0.01` prints as `numeric(0)`. A comparison against `numeric(0)` is true for every embedding, so the distinct-point walk accepts the first cell. The unrestricted and cutoff grids ran on that path. Both selected embeddings have more than 370 distinct coordinates on each axis after centering, scaling, and rounding to three decimals, and both are the top adjusted-LCMC cell. The manuscript threshold at n = 400 is 4. Later grids pass `min_distinct_pts = 4` explicitly. Those grids also selected their top cell. The walk did not change a winner on this pool.

`fit_metaspec` calls `ensemble_metaspec` from `methods-utils.R`. The first attempts sourced only `methods.R` and stopped before writing an embedding. The rerun sources `methods-utils.R` and then `methods.R`, which is the manuscript order. The failed attempts are recorded in `work/metaspec_first_attempt.txt`. No embedding from them is scored.

Two R processes printed a parse error after they had already written a complete embedding and the line `done`. Both coincided with edits to `run_r.R` while that process was open. The cutoff tuned LoCoMDS embedding and the random-draw-02 Multi-SNE embedding are 400 by 2 and finite, and their records are complete. They are scored. The log lines are kept.
