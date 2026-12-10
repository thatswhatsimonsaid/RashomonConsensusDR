# Related work and what would be new

This is a reading note, not a claim that REDR is new. The combination of two papers is not automatically a contribution.

## Already established

An and Tang (arXiv:2512.15802) aggregate several dimension-reduction embeddings, including different hyperparameters of the same algorithm, by CoMDS and LoCoMDS. The consensus step in this repository is that method. A result that only says "CoMDS on several embeddings works" repeats their paper.

Bai, Wang, Long, and Hu (AAAI 2017, doi:10.1609/aaai.v31i1.10732) fit one embedding to several distance matrices and learn view weights. Weighted multi-view MDS predates both source papers.

Sun, Huang, Parikh, and Rudin (arXiv:2604.00485) define empirical Rashomon sets of parametric DR embeddings and extract common neighborhood structure inside one method. They do not aggregate those sets with CoMDS.

Procrustes means and medians of repeated UMAP or t-SNE runs are an existing ensemble (for example arXiv:2608.14513). Stability of repeated embeddings is also measured by Procrustes correlation and rank correlation (scStability). A uniform average of a candidate pool is in this family. It is a baseline, not a proposed method.

Neighborhood disagreement across representation models is used as a reliability signal for foundation models (arXiv:2609.39848). That is a different task. It does warn against treating "Rashomon" plus "disagreement" as unused words.

## What is not settled by those papers

The open empirical question is narrower than "combine RashomonDR with CoMDS":

- Does discarding embeddings outside a native-loss band change the consensus, once the comparison is a size-matched draw from the same pool and a one-embedding-per-method consensus?
- Does any change show up in recovery of a two-dimensional unfolding, as opposed to ambient trustworthiness or a single curve parameter?
- When the score used for the band is only weakly related to latent error, does the band help, do nothing, or throw away useful views?
- Does a method-specific band keep a method that is consistently wrong, while a pooled threshold would drop it?

A publishable answer has to be one of those, with the baselines above, and it has to remain after independent replications. Checkpoint 2 did not establish a positive answer. Checkpoint 3 answered the S-curve version in the negative for the balanced surface.

## Checkpoint 4, still a pilot

The open question moved. CoMDS already aggregates heterogeneous embeddings. The empirical claim that would be new is narrower:

- When views preserve different intrinsic directions, a consensus of the complementary views recovers balanced geometry that the joint-only embeddings and a neighborhood-preservation filter both miss.
- That gain is the aggregator, not a within-method native-loss band. The band does not move.
- The same consensus does not invent a direction that no view contains.
- A pooled quality threshold is a different tool. It helps when a minority of views hold a direction the majority destroyed and the score tracks that error. It hurts when the score does not, and it hurts when the complementary views are the ones with worse full-matrix neighborhood preservation.

The four-replication pilot is consistent with that split. It is not a 25-replication confirmation, and LoCoMDS failed on two stretched pools where CoMDS did not. A paper would have to report the trustworthiness trade-off and the aggregator instability, and it would have to survive the cluster seeds in `experiments/study8_complementary/`. Beating Procrustes on complementary views is not, by itself, new: it is what CoMDS is for. The selection result is which rule keeps the complementary views and which rule deletes them.

## Consequence for the experiments

The S-curve replication compares Rashomon sets to matched unrestricted ensembles and to one embedding per method. Beating a single favorite embedding, or beating an untuned default, would not distinguish REDR from ordinary ensembling.

## Checkpoint 5

Sun, Huang, Parikh, and Rudin define the Rashomon set of a dimension-reduction loss as every parameterization within δ of the best loss (arXiv:2604.00485, Definition 3.1). Their extra term aligns non-neighbor pairs with PCA. The set is still one loss. It is not a union of embeddings that fail the full-matrix loss and succeed on different substructures.

Zheng, Zhu, Li, Pang, Wang, and Chen (arXiv:2004.03106) build a shared graph and a complementary graph for multi-view subspace clustering. The views are given, and the output is a clustering. An and Tang already aggregate given embeddings. Bai, Wang, Long, and Hu already combine given distance matrices.

Checkpoint 5 asked whether a Rashomon rule can discover those views from an unlabeled matrix and keep the ones a global score deletes. The local answer is no. Concatenating one-dimensional Isomaps of known blocks beats CoMDS of those blocks. After the columns are rotated, objective-specific bands, Pareto selection, and diversity rules do not beat Isomap, and the one clustering that beats Isomap on aligned columns is undone by its own 5% band. That is a boundary on the claim, not a new aggregator. A later claim has to beat unrestricted aggregation of the same automatic pool and beat Isomap after the blocks have been mixed, without using the latent coordinates to choose the pool.

## Checkpoint 6

The original proposal was to build a Rashomon set inside each dimension-reduction method and aggregate those sets with CoMDS or LoCoMDS. Checkpoint 6 runs that comparison on the An and Tang Gaussian mixture and Swiss roll, with the five parametric families from Sun et al. and a short alignment grid.

On the Gaussian mixture the clusters are already separated by PCA, and every consensus reaches adjusted Rand 1. On the Swiss roll the best InfoNCE embedding scores 0.792 and unrestricted CoMDS of the thirty parametric embeddings scores 0.750. The 5% loss band scores 0.753. Definition 3.2, the overlap band, quality weights, and size-matched draws stay within 0.003 of the unrestricted fit. Common-knowledge UMAP scores 0.706. The LoCoMDS unfold from the An and Tang manuscript was not reproduced with the eleven methods available here.

There is no remaining claim that a Rashomon restriction improves this consensus, makes it more stable, or makes it cheaper, on the simulations that motivated the two papers. The project should pause rather than search for another manifold on which the restriction wins.

## Checkpoint 7

Checkpoint 7 does not withdraw that pause, and it does not add a selection rule. It separates quality from diversity on synthetic embeddings and asks when a within-method relative band changes CoMDS.

The band beats unrestricted CoMDS only when bad draws sit inside every method and the score tracks error (severe identical copies, +0.042, 4 of 4). Full-pool Gibbs matches or beats the band there (−0.009, 0 of 4). The same band loses 0.403 when one method is a systematic mis-pairing, because a relative tolerance keeps that method and uniform weights then follow it. Method-balanced weights on the same retained set score 0.924. An oracle score inside each method still loses to the pool that ignores the score. A Swiss-roll pool of Isomap, t-SNE, UMAP, and PCA, plus one planted permuted t-SNE family, keeps all four permuted embeddings under the 5% band and falls behind unrestricted CoMDS, Gibbs, and a global trim.

The boundary is this. A within-method Rashomon band followed by uniform CoMDS is not a second algorithm on top of CoMDS. Where the score tracks fidelity, Gibbs weights already do the useful part. Where a whole family is homogeneously wrong, the relative band is the step that gives that family the majority. Neither fact is a claim that some other restriction, on some other pool, could not help. A later claim still has to beat unrestricted aggregation of the same embeddings and beat ordinary quality weights, without using the latent coordinates to choose the pool.

## Checkpoint 8

Checkpoint 8 asks whether those two regimes occur in trained UMAP, InfoNCE, negative t-SNE, NCVis, and PaCMAP embeddings. On a Swiss roll, an S-curve, and a digits subset, three seeds of a fixed objective have native spans of at most 0.022. The 5% band keeps every embedding, so the Rashomon consensus is the unrestricted consensus. UMAP at 50 neighbors is a weaker family whose own seeds still agree. That is the bad-family arithmetic, and it is a different objective, kept out of the native-loss band. The result does not add a method. It says the mechanism Checkpoint 7 isolated is not what these trained pools contain.

## Checkpoint 9

Checkpoint 9 asks whether changing the objective, rather than the seed, produces complementary geometry that a hierarchical Rashomon ensemble can use. Twenty configurations of UMAP, InfoNCE, negative t-SNE, NCVis, PaCMAP, t-SNE, Isomap, and PCA disagree more than seeds of one configuration. They do not preserve different intrinsic directions. The full pool scores worse than the fixed-objective pool on the S-curve (balanced triplet 0.728 against 0.763) and worse than one t-SNE on digits (trustworthiness 0.895 against 0.956). Where the 5% band removes anyone it removes one or two seeds, and the consensus does not improve. A gain from combining objectives did not appear, so there is no Rashomon effect to separate from that gain. The result does not add a method.

## Checkpoint 10

Checkpoint 10 asks whether the negative results are themselves a characterization: can disagreement, quality spread, loss span, or redundancy predict when CoMDS beats the embedding an unsupervised rule would return? They cannot. On the trained pools the difference is negative in 9 of 10 balanced comparisons. Quality weights beat the selected embedding in 0 of 8 stored comparisons, and LoCoMDS in 0 of 10. The nuisance comparisons for those two rules are ties. In the planted factorial the same disagreement occurs with a gain and with a loss. The gain over a competent single view remains the Checkpoint 4 construction, where the views were built from different latent directions and between-view overlap is below 0.18. No selector was fit. The contribution is the boundary, not a method. An and Tang already warn that CoMDS follows outliers and meaningless long distances. These pools add the case their warning does not cover: near-best embeddings that share a missing direction, where the consensus follows the majority and loses to the best member.

## Checkpoint 13

Krogh and Vedelsby (NIPS 1995) already decompose ensemble squared error into mean member error minus disagreement. Carroll and Chang (Psychometrika 1970) already represent complementary spaces by INDSCAL axis weights. Checkpoint 13 writes those identities against the checkpoint record. The sign of "average versus best member" is not a function of the ensemble: the same two numbers change sign when the target changes. A loss band is inert when the loss span sits inside the tolerance. Those statements explain the negative checkpoints. They do not add an aggregator, and they do not make the combination of the two source papers a new method.

## Checkpoint 14

Checkpoint 14 asks whether multiplicity inside a loss band ranks latent neighbors better than the unrestricted ensemble, the ambient distances, and one trustworthiness-selected embedding. The scores it computes are already named elsewhere. Neighborhood frequency is the Checkpoint 12 baseline and was already passed to `weightmat` in Checkpoint 1. Equation 5, Appendix B, and the published common-knowledge code are three versions of Sun, Huang, Parikh, and Rudin's score. Distance variance and squared-distance variance are ordinary dispersion summaries; an inverse-variance weight would be a known pair weight with a new input. The pilot does not fit that weight. On five S-curve draws the trained bands either keep every neighbor-stress restart or drop t-SNE initializations without beating the observation graph. Squared-distance variance does rank latent length for unbiased planted copies, and that fact does not use a loss threshold. The result is a boundary on the revised hypothesis, not a consensus method.

## Checkpoint 15

Checkpoint 15 asks whether the same set is more useful as a description of geometric uncertainty than as a pool to average. Necessary, possible, and excluded edges are the events \(s_{ij}=1\), \(0<s_{ij}<1\), and \(s_{ij}=0\) from Checkpoint 12. Distance ranges are ensemble dispersion, and as an MDS input they are the interval dissimilarities of Denœux and Masson (Pattern Recognition Letters, 2000), which those authors present as an alternative to INDSCAL rather than as a change to it. Equation 5, Appendix B, and `experiment_2.py` are three different functions; a four-embedding example gives them three different winning edges. A loss tie need not determine the neighborhood, and a finite trained list does not certify the continuous sublevel set. Quadratic growth would bound distances, and the DR losses in this project are not globally strongly convex once rigid motions are acknowledged. No new CoMDS objective follows.

## Checkpoint 16

Checkpoint 16 corrects `knn_indices`. On scikit-learn 1.9.1 the old helper returned neighbors 2 through \(k+1\). The corrected rankings raise Checkpoint 14's average precisions and raise the observation baseline with them. The frozen gate still records 0 passes on the stored embeddings and on a neighbor-stress refit that trained on the true nearest neighbors. Loss-band membership, balanced triplet accuracy, and scikit-learn trustworthiness did not use the helper. The correction is a change to a utility function. It does not add a consensus method. The paired numbers and the errata pointer are in [`CHECKPOINT_16_BUG_AUDIT.md`](CHECKPOINT_16_BUG_AUDIT.md) and [`ERRATA.md`](ERRATA.md).
