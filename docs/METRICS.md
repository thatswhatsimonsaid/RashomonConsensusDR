# Evaluation metrics

Definitions below match the functions in `redr/redr/metrics.py`, `redr/redr/intrinsic.py`, and `redr/redr/diversity.py`. Where a study script uses a different aggregation, the difference is named.

Notation: \(X\) is the observation matrix, \(Z\) is a two-dimensional embedding, \(n\) is the number of points, and \(k\) is a neighborhood size. \(N_k(i; A)\) is the set of \(k\) Euclidean nearest neighbors of point \(i\) in matrix \(A\), excluding \(i\).

## Unsupervised scores

These scores use only \(X\) and \(Z\). They are eligible for model selection. Trustworthiness at \(k = 10\) is the selection score in Checkpoints 8–10.

### Trustworthiness

`sklearn.manifold.trustworthiness(X, Z, n_neighbors=k)`.

A neighbor of \(i\) in \(Z\) that is not a neighbor of \(i\) in \(X\) is a false neighbor. The penalty uses the rank of that point in \(X\). The score is 1 when every embedding neighborhood is an observation neighborhood. The implementation is scikit-learn’s, including its rank convention.

### Continuity

`continuity(X, Z, k)`.

This is the Venna–Kaski twin of trustworthiness. A neighbor of \(i\) in \(X\) that is not a neighbor of \(i\) in \(Z\) is missing. The penalty uses the rank of that point in \(Z\):

\[
1 - \frac{2}{n k (2n - 3k - 1)} \sum_i \sum_{j \in N_k(i;X) \setminus N_k(i;Z)} \big(\mathrm{rank}_Z(i,j) - k\big).
\]

The score is 1 when every observation neighborhood survives in the embedding. The docstring in the code says the same thing. It is not scikit-learn’s trustworthiness with the arguments swapped. The rank matrix is computed in this file.

### Neighborhood preservation

`neighborhood_preservation(X, Z, k)` is the mean, over points, of \(|N_k(i;X) \cap N_k(i;Z)| / k\).

It is an overlap fraction, not the Jaccard index. A point whose two neighborhoods share \(k/2\) members contributes 0.5.

### Neighborhood overlap between embeddings

Two different functions exist.

Checkpoint 9, `redr/scripts/run_cross_objective.py`, `_jaccard`, averages the pointwise Jaccard index of two embeddings’ \(k\)-neighborhoods:

\[
\frac{1}{n}\sum_i \frac{|A_i \cap B_i|}{|A_i \cup B_i|} = \frac{1}{n}\sum_i \frac{|A_i \cap B_i|}{2k - |A_i \cap B_i|}.
\]

`redr/redr/diversity.py`, `pairwise_neighborhood_overlap`, instead takes the Jaccard index of the two \(k\)-nearest-neighbor adjacency matrices as wholes: sum of elementwise minima divided by sum of elementwise maxima. Checkpoint 8 uses that function. A number called “overlap” in a Checkpoint 8 table is not the same aggregation as the same word in a Checkpoint 9 table.

### Adjusted LCMC

`lcmc(X, Z, k)` is neighborhood preservation minus \(k/(n-1)\), the Chen and Buja adjustment for the overlap expected from a random neighborhood of size \(k\). `multi_k_lcmc` averages that quantity over a list of \(k\). Checkpoint 6 reports `lcmc_k20`, this score at \(k = 20\).

### Triplet accuracy against the observations

`triplet_accuracy(X, Z)` draws ordered triples \((i,j,k)\) with three distinct indices. The triple agrees when \(j\) is closer to \(i\) than \(k\) is in both \(X\) and \(Z\), or farther in both. Ties in \(X\), absolute distance difference below \(10^{-8}\), are dropped. The default sample is 4000 triples from a NumPy generator. Study runners usually pass one saved triple list so every embedding is scored on the same triples.

### Distance-rank correlation

`distance_rank_correlation` is the Spearman correlation of the upper triangles of the two Euclidean distance matrices.

### Scale-adjusted distance error

`scale_adjusted_distance_error` divides each upper triangle by its mean, then takes the mean absolute difference. Checkpoint 9’s global disagreement between two embeddings is this quantity. Local disagreement restricts the mean to pairs that are among each other’s 15 nearest neighbors in the observation space.

### Label-free silhouette

`evaluate_embedding` computes a Euclidean silhouette only when labels are passed and there are at least two classes. Those labels are evaluation-only.

## Scores that use latent coordinates

These are outcomes. They are not membership rules, except rows labeled oracle.

Let the unfolded coordinates be \(U \in \mathbb{R}^{n \times 2}\), with arc length in column 0 and the second intrinsic coordinate in column 1.

### Isometric intrinsic triplet accuracy

`intrinsic_triplet_isometric` is `triplet_accuracy(U, Z)` on the raw unfolding. If the arc column has a much larger range than the second column, most random triples are decided by the arc. A method can score well here while destroying the short direction.

### Balanced intrinsic triplet accuracy

`balance_axes` subtracts the column mean and divides each column by its standard deviation. `intrinsic_triplet_balanced` is `triplet_accuracy` on that rescaled \(U\). Each axis then has unit variance, so a triple is not automatically decided by the longer raw axis.

Balancing changes the target. It is not a claim that the two intrinsic units are scientifically equivalent. Reports give both numbers. The primary synthetic comparison in Checkpoints 3–10 is the balanced score, because the isometric score was hiding a lost short axis.

### Coordinate-specific triplet accuracy

`arc_triplet_accuracy` and `height_triplet_accuracy` replace \(U\) by a one-dimensional coordinate padded with a column of zeros, and then run the same triple test. They ask only whether order along that coordinate is preserved. They are not a two-dimensional recovery score. On the S-curve, arc triplets near 0.90 and height triplets near 0.55 mean the curve is ordered and the short axis is not.

### Intrinsic neighborhood and rank scores

`intrinsic_neighborhood` is neighborhood preservation of \(Z\) against raw \(U\). `intrinsic_neighborhood_balanced` uses the rescaled \(U\). The rank-correlation and scale-adjusted distance variants are named the same way in `intrinsic_recovery`.

## Scores that use labels

Digits and the Gaussian mixture only. The column names start with `eval_` when the runner is explicit.

### Label purity

`_neighbor_purity` in `redr/scripts/run_natural_diversity.py`, and the same calculation in `run_cross_objective.py`: for each point, the fraction of its 10 embedding neighbors that share its label, averaged over points. Checkpoint 6’s `neighbor_purity` is this kind of score on the Gaussian labels. It is not used to select an embedding.

### Adjusted Rand index

Scikit-learn `adjusted_rand_score` between the true labels and a 10-means clustering of the embedding (`KMeans` with `n_init=10`, `random_state=0`, after standardizing the two coordinates). Checkpoint 6 uses the same index on its mixture. An adjusted Rand of 1 means the clustering matches the labels up to a permutation. It does not mean the geometry is isometric.

## Procrustes error

`procrustes_rmse(A, B)` in `redr/redr/diversity.py` centers both clouds, scales each by the root mean square of its centered row norms, applies the orthogonal Procrustes rotation from the first to the second, and returns the root mean square residual. It removes translation, scale, and rotation. It does not remove a nonlinear warp. Checkpoint 6 uses it as a stability score: the distance between an embedding of the clean mixture and the embedding of the same points after Gaussian noise of scale 0.25.

## Consensus stability

There is no separate stability formula. What the studies report instead:

- Procrustes distance between clean and noise-perturbed fits, Checkpoint 6, `results/checkpoint6/noise.csv`, column `procrustes_to_clean`.
- The spread of a metric across independent data seeds, the `std` columns in the summary CSV files.
- Whether a second seed block, Checkpoint 7 confirmation seeds 21000–21003, keeps the sign of a difference.

A small standard deviation across seeds is not evidence that the consensus recovered a direction the members missed.
