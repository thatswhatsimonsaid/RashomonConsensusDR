# Checkpoint 17F protocol

Locked before any new aggregation score. The parent is Checkpoint 17E, commit `89991d3`, pull request 24. No new candidate training. No new 81-cell LoCoMDS search. No new Sun refit. No new aggregator.

The archived Swiss-roll pilot (seed 331) stays separate from the nine independent realizations. Repeated scores of that one pool, and aggregators fit on the same embeddings, are not independent replications.

## Unified table

One row per scored candidate or aggregation in Checkpoints 17C, 17D, and 17E. Columns are the dataset realization, the base objective, the candidate-generation grid, the candidate identifiers, the native loss, the selection condition, epsilon and the retained fraction, the aggregator, how its hyperparameters were chosen, the evaluation metrics, the runtime, and the convergence flag.

Checkpoint 17C's column `arc_triplet_accuracy` is the parameter-t ordering. It is stored as `parameter_triplet_accuracy`. True arc length was not in that file. Checkpoint 17E already separates the two.

The verification recomputes the primary contrasts from `evaluation.csv`. It checks, in particular, whether Meta-Spec UMAP on the UMAP pilot and on the InfoNCE pilot is above the lowest-native individual, the highest-trustworthiness individual, and the latent-oracle individual, for both the restricted pool and the unrestricted pool. Those three individuals are named separately. The oracle is not a selector.

## Inclusion paths

Manifold pools only: the archived Swiss roll and the six independent Swiss-roll and S-curve realizations. Candidates are sorted by the seed-0 native loss, then by filename. Each distinct loss value `v` defines the nested set of candidates with loss at most `v`. The exact multiplicative epsilon is `(v - L_min) / max(|L_min|, 1e-8)`.

For every nested set the descriptor records the count and fraction, that epsilon, the native-loss range, the alignment weights, the training seeds, the mean and best individual balanced triplet accuracy, pairwise Procrustes disagreement, neighborhood overlap, and pairwise distance disagreement. The individual latent scores are descriptive. They do not choose a threshold.

Embedding-only aggregators on every nested set, reusing a saved fit when the member set matches: generalized Procrustes, one-shot Procrustes, averaged-distance MDS, concatenation PCA, mean-affinity spectral embedding, CoMDS, and Meta-Spec. Meta-Spec is one call and returns kPCA and UMAP together. A singleton is the member itself. Sun is not refit. A nested set is given Sun's existing refit only when a saved run has the same members; otherwise Sun is unevaluated on that set.

If one Meta-Spec fit on a pool exceeds 180 seconds, later Meta-Spec fits on that pool are not started. CoMDS fits are not skipped for time. An iteration count of 300 is a cap hit and is not convergence.

Plots of consensus against epsilon, retained count, retained fraction, mean individual quality, and geometric diversity are exploratory. They are not an epsilon rule.

## Leave-one-out on the two S-curve wins

The two realizations are S-curve seeds 44001 and 44002. On 44001 the unrestricted tuned LoCoMDS fit beat the oracle individual. On 44002 unrestricted concatenation PCA and averaged-distance MDS did. The analysis is retrospective and does not become a selection rule.

For both realizations, each candidate is removed from the unrestricted pool and the pool is refit with generalized Procrustes, one-shot Procrustes, averaged-distance MDS, concatenation PCA, spectral fusion, and CoMDS. Each candidate that is outside the epsilon-0.05 set is also added to that set and those same methods are refit. A candidate already inside the set has addition delta zero.

`loo_delta` is the score without the candidate minus the score of the full pool. Positive means the removed candidate was harmful. `addition_delta` is the score of the Rashomon set plus the candidate minus the Rashomon score. Positive means the added candidate helped.

Tuned LoCoMDS is not retuned. On S-curve 44001 only, leave-one-out and the full pool are refit at the already selected cell, tau 0.001 and percentile 0.6, with `itmax = 300`, `eps = 1e-6`, `weightlam = 0`, and `min_distinct_pts = 0.01 * n`. That procedure is named `locomds_held_fixed`. A fully retuned leave-one-out is not run.

## Shared geometric errors

Frozen triplets already on disk. For balanced latent distance, arc length, and height separately, each triplet is marked recovered or not for every candidate and for each saved restricted and unrestricted aggregate. The counts are: recovered by every candidate, by some but not all, by none, by the aggregate, lost after restriction, and gained after restriction. Sun counts a triplet as recovered when at least two of the three refit seeds recover it. Latent 10-neighbor edges are counted the same way. This is a retrospective diagnostic.

## Sun graphs

Saved `edges.npy` files only. For each manifold realization and the archived pool, compare the ambient 10-neighbor graph, the full-pool refined graph, the Rashomon refined graph, the weight-cutoff refined graph, and the ten cardinality-matched random refined graphs. Record edge overlap, latent-neighbor precision and recall at 10 neighbors for arc length, height, and the balanced unfolding, the distribution of absolute arc and height gaps on edges, connected components, degree, and edges added or removed relative to the ambient graph. Graph quality is reported beside, and not substituted for, the embedding scores.

## InfoNCE reference loss

No new InfoNCE training. The 24 saved embeddings are scored on frozen PaCMAP reference draws. Seeds, in order, are 0, 1, 2, then 100 through 116. Seeds 0, 1, and 2 are the existing pair files. The later seeds are generated once and saved. Membership uses temperature 0.5. Temperature 1.0 is stored and does not choose members. The same pairs are used for every candidate.

Cumulative sizes are 1, 2, 3, 5, 10, and 20. Stability is declared only if all three hold: the mean pairwise Jaccard of the 20 single-draw epsilon-0.05 sets is at least 0.8, the membership from the mean loss of the first 10 draws equals the membership from the first 20, and the same candidate is the minimum in at least 16 of 20 draws. Otherwise InfoNCE stays unresolved for loss-restriction comparisons. Epsilon is not increased.

## Heterogeneous pool

Swiss roll seed 44001. The PaCMAP, UMAP, and InfoNCE files share one `X` and one triplet file; the analysis checks those bytes and the row counts before any fit. Raw losses are not compared across objectives.

The primary pool is PaCMAP plus UMAP. InfoNCE is added only if the stability rule above passes. Otherwise InfoNCE is reported as its existing separate pilot and is not placed in a loss-restricted mixture.

Conditions, uniform candidate weights unless the name says balanced:

- A. All PaCMAP and UMAP embeddings.
- B. Epsilon 0.05 inside each objective, then the union, uniform weights.
- C. All embeddings, each objective given equal total weight.
- D. The restricted union, each objective given equal total weight.
- E. The lowest-native embedding of each objective, then aggregated.
- E-trust. The highest-ambient-trustworthiness embedding of each objective, then aggregated. This is the common observable selector. It does not use the latent oracle.

Objective-balanced weights are passed to one-shot Procrustes, generalized Procrustes, averaged-distance MDS, spectral fusion, and CoMDS, which already take source weights. Concatenation PCA, Meta-Spec, Multi-SNE, and Sun are not given a weighted variant. They are uniform-only and are marked not applicable on C and D.

## Budget

Analyses read saved arrays first. New fits are the nested inclusion paths, the two S-curve leave-one-out designs, the held-fixed LoCoMDS cell, and the heterogeneous pool. Runs skip a finished output directory. Omitted cells stay omitted and are not filled with zero.
