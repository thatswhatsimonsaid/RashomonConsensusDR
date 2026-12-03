# Checkpoint 12 — Can Rashomon-stable neighborhoods improve consensus?

2 December 2026 (America/Los_Angeles). No new dimension-reduction fits. No CoMDS or LoCoMDS fit. Checkpoints 1–11 are unchanged.

**Recommendation: stop.** The neighborhood support proposed here is already a CoMDS pair weight, and on the stored Checkpoint 11 pools it does not identify latent neighbors better than the observation graph. Where the embeddings agree, they agree on the noisy neighborhood graph. Requiring agreement also deletes complementary edges. There is no remaining mechanism, distinct from Sun, Huang, Parikh, and Rudin and from CoMDS/LoCoMDS, that these pools can support.

## 1. What the two papers define

### Loss Rashomon set

Sun, Huang, Parikh, and Rudin (arXiv:2604.00485), Definition 3.1. For a parametric map \(F_\theta\) and a DR loss \(L_{\mathrm{DR}}\),

\[
\mathcal{R}_{\mathrm{loss}}(X, F, \delta, L_{\mathrm{DR}})
= \{\theta : L_{\mathrm{DR}}(X, F_\theta) \le L_{\mathrm{DR}}(X, F_{\theta^\star}) + \delta\}.
\]

\(\delta\) is an absolute gap. Our `membership_mask` uses a multiplicative gap, \(L \le L^\star + \varepsilon \max(|L^\star|, 10^{-8})\). Checkpoint 11 kept that rule so the pools stay comparable with Checkpoints 8–10. At a UMAP reference loss near 0.22, \(\varepsilon = 0.05\) is an absolute gap of about 0.011, and that band kept 93–99% of the 25 restarts.

### Graph Rashomon set

Definition 3.2 is a set of embeddings, not a set of edges. Fix a high-dimensional \(k\)-nearest-neighbor relation on \(X\). For an embedding \(y\), the matrix \(W^y\) has the high-dimensional adjacency and low-dimensional weights: if \(i \notin k\mathrm{NN}(j)\), then \(W^y_{ij} = 1\); otherwise

\[
W^y_{ij} = \frac{\|y_i - y_j\|_2^2 + \gamma}{\|y_i - y_j\|_2^2 + \gamma + 1}.
\]

Embeddings are standardized to mean zero and mean squared norm one before this weight is computed. Definition 3.3 sets the soft Jaccard distance

\[
d(W^{y}, W^{z})
= 1 - \frac{\sum_{ij} \min(W^y_{ij}, W^z_{ij}) / (W^y_{ij} + W^z_{ij})}{\sum_{ij} \max(W^y_{ij}, W^z_{ij}) / (W^y_{ij} + W^z_{ij})}.
\]

The graph Rashomon set relative to a reference collection \(S\) is

\[
\mathcal{R}_{\mathrm{graph}}(Y; k\mathrm{NN}; S)
= \left\{ y \in Y : \frac{1}{|S|} \sum_{z \in S} d(W^y, W^z) \le \epsilon \right\}.
\]

It contains embeddings whose weighted neighbor matrices are close to those of \(S\). The adjacency is the high-dimensional graph. The low-dimensional embedding only changes the weights on that fixed adjacency.

### Persistent neighborhoods in the paper

Section 5 does not define persistence as the fraction of embeddings in which \((i, j)\) is a low-dimensional nearest neighbor. Candidate pairs are the high-dimensional \(m\)-nearest neighbors, with \(m > k\). For each such pair the paper estimates, from a calibration set of embeddings, a median distance \(\mu^\star_{ij}\), a standard deviation \(\sigma^\star_{ij}\), a supremum \(m^\star_{ij}\), and a global median \(M^\star\). Equation (5) scores one embedding \(y\) by

\[
\Psi_{ij}(y) =
\begin{cases}
d^y_{ij} + \lambda \sigma^\star_{ij} & \text{if } d^y_{ij} \le M^\star, \\
m^\star_{ij} + \lambda \sigma^\star_{ij} & \text{otherwise.}
\end{cases}
\]

Algorithms 1 and 2 average the rank or the value of \(\Psi\) over a test set of embeddings and keep the \(k\) lowest-scoring neighbors of each point. The implementation in `experiment_2.py` is the mean-score version: robust standard deviation of the low-dimensional distances on a high-dimensional 50-nearest-neighbor candidate list, plus a normalized distance term, then the lowest-scoring 10 edges for PaCMAP or 30 for the contrastive methods. The refined graph is handed back to the same DR trainer. `redr/redr/common_knowledge.py` repeats that score. It does not call CoMDS.

Theorem 5.1 is a Bernstein bound on the sign of \(\mathbb{E}[\Psi_{ij^\star} - \Psi_{ij'}]\). It says that a pair with smaller \(\Psi\) can be certified against another pair as the number of embeddings grows. The expectation is over embeddings drawn from the Rashomon set. If every draw shares the same wrong neighborhood, the expectation certifies the wrong pair.

### CoMDS and LoCoMDS

An and Tang (arXiv:2512.15802) fit one configuration by SMACOF INDSCAL. In the vendored `smacofIndDiff`, the pair-weight matrices default to `initWeights`, which is the all-ones matrix with missing pairs set to zero. Passing `weightmat` replaces those matrices. The stress keeps the same form,

\[
\sum_{m=1}^{M} \alpha_m \sum_{i < j} v_{ij}^{(m)} \bigl( \delta_{ij}^{(m)} - d_{ij}(Z) \bigr)^2,
\]

with \(v^{(m)}\) equal to the supplied matrix instead of ones. Source weights \(\alpha_m\) are the separate `weights` argument. Our bridge copies one \(n \times n\) matrix onto every view and sets `weightlam = 1e-6` when a matrix is present. That is the existing pair-weight slot. It is not a new objective.

`locoMDS` does not take `weightmat`. `localSmacofIndDiff` builds a weight per view: a pair in view \(m\) gets weight 1 when its distance is below the `percentile` quantile of that view, and weight \(10^{-12}\) otherwise, plus a \(\tau\)-scaled pull on the non-local pairs. The bridge records this and skips the combination. LoCoMDS reliability is “short in this view.” It is not “agreed across views.”

Checkpoint 1 already passed the low-dimensional \(k\)-nearest-neighbor frequency, `edge_weight_matrix` in `redr/redr/rashomon.py`, through that CoMDS slot. Checkpoint 2 reports that this positive-neighborhood `weightmat` lowered Iris trustworthiness to 0.955 and triplet accuracy to 0.873, the weakest of the weight rules tried there. Checkpoint 6’s `graph_rashomon_comds` did not implement Definition 3.2 either: it kept embeddings whose neighborhood overlap with the most typical member of their method was at least the median overlap, then called uniform CoMDS.

## 2. The support this checkpoint can actually test

For a finite list \(R = \{Z^{(1)}, \ldots, Z^{(T)}\}\) and a neighbor count \(k\),

\[
s_{ij}(R) = \frac{1}{T} \bigl|\{ t : j \in k\mathrm{NN}(i; Z^{(t)}) \}\bigr|.
\]

This is directed low-dimensional agreement. It differs from Definition 3.2, which returns embeddings, and from \(\Psi\), which scores high-dimensional candidate edges by distance and cross-embedding variance. \(s_{ij} = 1\) means every retained embedding uses the edge. It does not mean the edge is a neighbor on the latent manifold, and it does not mean the edge is absent from a shared distortion.

Three regimes follow from the definition.

Independent perturbations of a true embedding. Edges that survive in most draws are more often true, and edges that appear in only one draw are often noise. Support raises precision and lowers recall. On an S-curve of 120 points, eight copies of the balanced latent coordinates plus independent \(N(0, 0.08^2)\) noise, \(k = 8\): one copy has precision 0.772 against the latent 8-nearest neighbors; edges with \(s_{ij} \ge 0.8\) have precision 0.984 and recall 0.507. The assumption is that the errors are independent and the truth is the stable part.

Complementary axes. One embedding keeps the arc and collapses height; the other keeps height and collapses arc. An edge that only one axis preserves has support \(1/2\). Unanimous support on the same S-curve keeps 75 directed edges, recall 0.027 of the latent 8-nearest neighbors, precision 0.347. The union, \(s_{ij} \ge 0.5\), has recall 0.469. Requiring agreement deletes the complementary edges. Uniform CoMDS is the operation that can use both embeddings. Support weighting downweights each of them.

Shared collapse. Eight copies of the arc-only embedding, plus independent \(N(0, 0.02^2)\) noise, agree. Edges with \(s_{ij} \ge 0.8\) have precision 0.249 against the two-dimensional latent neighborhoods. The true embedding’s own neighborhoods have precision 1. High support certifies the collapsed graph.

These three constructions are `redr/tests/test_graph_support.py`. A positive use of \(s_{ij}\) as a CoMDS weight needs the first regime: errors independent across the retained embeddings, the latent edges among the stable ones, and the observation graph not already a better description of those edges. Complementary structure violates the first condition. A method that embeds the same wrong graph in every restart violates the second.

## 3. What is already known

| Proposal | Where it already exists |
| --- | --- |
| Embeddings whose weighted high-d graphs are close | Definition 3.2. Not a CoMDS input. |
| Keep high-d candidate edges with low \(\Psi\), then refit the same DR method | Section 5, Algorithms 1–2, `experiment_2.py`, `common_knowledge.py`. |
| Pair weights inside the CoMDS stress | `weightmat` in `smacofIndDiff`. Default is all ones. |
| Low-d \(k\)NN frequency as that pair weight | `edge_weight_matrix`, Checkpoint 1. Hurt the Iris fit in Checkpoint 2. |
| Downweight long pairs inside each view | LoCoMDS, \(\tau\) and `percentile`. No cross-view vote. |
| Keep embeddings that agree with a typical member, then uniform CoMDS | Checkpoint 6 `graph_rashomon_comds`. Not Definition 3.2. |

Weighted multi-view MDS and co-association graphs are older than both source papers. `research/NOVELTY.md` already records that Sun et al. extract common neighborhoods inside one method and do not pass them to CoMDS, and that a CoMDS result on several embeddings repeats An and Tang. Feeding \(s_{ij}\) to `weightmat` is an input choice for an objective An and Tang already publish. It does not change the stress. LoCoMDS cannot receive it without leaving their algorithm.

Checkpoint 9 found that cross-objective disagreement does not split intrinsic axes, and that consensus of the heterogeneous pool loses to the best single embedding. Checkpoint 10 found full CoMDS worse than the trustworthiness-selected embedding in 9 of 10 trained comparisons. Checkpoint 11 found that noise increases Procrustes scatter among 25 UMAP restarts while balanced triplet accuracy falls in every replication, and that the 5% band stays nearly inactive. None of those pools is the independent-perturbation regime above.

## 4. Stored UMAP restarts

The measurement uses the Checkpoint 11 S-curve embeddings that the 5% reference-loss band retains: about 24 of 25 seeds at each noise level. No model was retrained. Support is compared with three graphs that do not use the latent coordinates to choose edges: the 15-nearest neighbors of the noisy standardized observations, the same graph on the clean observations, and the 15-nearest neighbors of the embedding with the highest trustworthiness at 10 neighbors on the noisy data. Precision and recall are against the 15-nearest neighbors of the balanced latent coordinates. That comparison is evaluation only.

The stopping rule was fixed in `analyze_graph_support.py` before this table was read. A CoMDS run would require, at \(\sigma = 0\), precision of \(s_{ij} \ge 0.8\) to beat both the observation graph and the trustworthiness-selected embedding by at least 0.05, and at most 90% of those edges to also be observation neighbors. The rule fails. CoMDS was not fit.

Mean of five replications:

| \(\sigma\) | Noisy 15-NN | Clean 15-NN | Best embedding | \(s \ge 0.5\) | \(s \ge 0.8\) | \(s = 1\) | Recall at 0.8 | Overlap of \(s \ge 0.8\) with the noisy graph |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.649 | 0.649 | 0.613 | 0.607 | 0.630 | 0.658 | 0.550 | 0.885 |
| 0.05 | 0.624 | 0.649 | 0.593 | 0.587 | 0.605 | 0.625 | 0.521 | 0.873 |
| 0.10 | 0.584 | 0.649 | 0.558 | 0.556 | 0.571 | 0.586 | 0.469 | 0.867 |
| 0.20 | 0.487 | 0.649 | 0.484 | 0.485 | 0.498 | 0.517 | 0.391 | 0.849 |
| 0.40 | 0.313 | 0.649 | 0.321 | 0.329 | 0.347 | 0.367 | 0.226 | 0.801 |

At \(\sigma = 0\), \(s_{ij} \ge 0.8\) is less precise than the observation graph in all five replications (mean gap −0.020, range −0.030 to −0.010). It is more precise than the trustworthiness-selected embedding by 0.008 to 0.030, under the 0.05 margin. At \(\sigma = 0.40\), support beats the noisy graph in all five replications, by 0.017 to 0.044 (mean 0.034). Precision is still 0.347, recall at support 0.8 is 0.226, and 80% of the retained edges are noisy-observation neighbors. The clean observation graph stays at 0.649 because neither the clean point cloud nor the latent coordinates change with \(\sigma\). Support follows the noisy graph down. It does not recover the clean graph.

![Precision of agreed edges against the latent 15-nearest neighbors](../results/checkpoint12/graph_support/figures/support_precision.png)

This is the shared-distortion example on trained embeddings. The useful example remains the independent-perturbation construction, which these restarts are not. The complementary-axis construction shows the other failure: unanimous support would throw away the edges Checkpoint 4 needed CoMDS to combine.

## 5. What a positive result would have required

All of the following, at once:

- Retained embeddings err independently, so the stable edges are the true ones rather than a copied mistake.
- The target information is the intersection of the neighborhoods, not a direction that only some embeddings preserve.
- That intersection is more accurate, by a margin fixed in advance, than the high-dimensional observation graph and than the single embedding an observable score would select.
- The gain is not already produced by LoCoMDS’s within-view local weights or by retraining one DR method on the \(\Psi\) graph.

Checkpoint 11’s UMAP pools meet none of the first three. Adding \(s_{ij}\) as `weightmat` would upweight a graph that is mostly the noisy 15-nearest-neighbor graph. That cannot distinguish a shared distortion from a reliable relationship, because the shared distortion is the relationship the embeddings agree on.

## 6. Recommendation

Do not add a Rashomon neighborhood weight to CoMDS or LoCoMDS. Do not refit these pools in search of a threshold where \(s_{ij}\) wins. The binary support is not Definition 3.2 and not \(\Psi\), the CoMDS slot that would receive it already exists and was already worse on Iris, and the stored S-curve restarts use that support to reproduce the observation graph.

The paper’s own next operation, if it were pursued, would be their refined graph fed back to one DR trainer. That is their method. It is not a consensus objective, and this checkpoint does not claim it would recover the latent S-curve once every restart has followed the same noisy neighborhoods.
