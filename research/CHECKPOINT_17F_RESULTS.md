# Checkpoint 17F results

Empirical diagnostics only. No new aggregator and no new candidate training. The protocol was committed in `228d25c` before any new aggregation score. The archived Swiss-roll pilot (seed 331) is kept separate from the nine independent realizations. Aggregators fit on the same embeddings are not independent replications, and the UMAP and InfoNCE pilots are the same Swiss roll as PaCMAP seed 44001.

New fits ran from 3:08 PM to 6:27 PM Pacific Time on December 15, 2026. They are the nested inclusion paths, the two S-curve leave-one-out designs, the held-fixed LoCoMDS cell, and the heterogeneous pool. Everything else reads saved arrays.

## Unified Checkpoint 17C–17E table

`research/checkpoint17f/work/unified_results.csv` has 2,852 rows. Each row carries the realization, the objective, the candidate-generation grid, the candidate identifier when the row is a candidate, the native loss, the selection condition, epsilon and the retained fraction, the aggregator, the hyperparameter procedure, the metrics, the runtime, and the convergence flag. `evidence_role` separates the Checkpoint 17C pilot, the Checkpoint 17D rescoring of that same pool, the Checkpoint 17E epsilon sweep of that same pool, the nine independent realizations, and the two objective pilots. `aggregator_family` groups one-shot Procrustes with generalized Procrustes, the three LoCoMDS procedures, and the two Meta-Spec products.

Checkpoint 17C's `arc_triplet_accuracy` column is the parameter-t ordering. The unified table stores it as `parameter_triplet_accuracy`. True arc length was not in that file.

### Primary comparisons, recomputed

The archived CoMDS score at epsilon 0.05 is 0.77125. The three independent Swiss-roll CoMDS differences, restricted minus unrestricted, are +0.0125, +0.0170, and +0.02825. Both match Checkpoint 17E.

Meta-Spec UMAP beats the lowest-native individual, the highest-trustworthiness individual, and the latent-oracle individual on both pilots, with and without restriction.

| Pilot | Pool | Meta-Spec UMAP | Lowest native | Highest trust | Oracle individual |
| --- | --- | ---: | ---: | ---: | ---: |
| UMAP | unrestricted | 0.7555 | 0.7223 (`0.01_0.9_1.npy`) | 0.7230 (`0_0.9_1.npy`) | 0.7230 (same file) |
| UMAP | epsilon 0.05 | 0.7540 | 0.7223 | 0.7230 | 0.7230 |
| InfoNCE | unrestricted | 0.7570 | 0.6758 (`0.01_0.9_2.npy`) | 0.7118 (`1_0.9_1.npy`) | 0.7210 (`0.01_0.9_0.npy`) |
| InfoNCE | epsilon 0.05 | 0.7393 | 0.6758 | 0.7118 | 0.7210 |

Checkpoint 17E rounded the unrestricted UMAP score to 0.756. The table value is 0.7555. The comparison is unchanged. On the UMAP pilot the oracle and the highest-trust candidate are the same embedding. On the InfoNCE pilot they are different, and Meta-Spec UMAP is above both. The oracle is a diagnostic, not a selector. The Checkpoint 17E report and the pull-request text agree.

## Inclusion paths

Seven manifold pools, each with 24 candidates and 24 distinct native losses, so each nested set adds one candidate. The exact multiplicative epsilon of a set is `(L - L_min) / max(|L_min|, 1e-8)` at the last included loss. The epsilon-0.05 sets are prefixes of this order. Their exact thresholds are 0.032 (archived, 6 candidates), about 0.03 to 0.04 (Swiss rolls, 15 candidates), and 0.020, 0.018, and 0.047 (S-curves, 6, 11, and 10 candidates).

Generalized Procrustes, one-shot Procrustes, averaged-distance MDS, concatenation PCA, spectral fusion, CoMDS, and Meta-Spec were fit at every prefix. A saved fit was copied when the member set matched. Sun was not refit. A nested set receives Sun's score only when a saved refit has the same members. The paths are descriptive. The latent score was not used to pick a threshold.

On the three independent Swiss rolls, the best balanced score along the CoMDS, concatenation, distance, and Procrustes paths is the lowest-loss individual, with one exception. On Swiss roll 44003, CoMDS of the first four candidates scores 0.777 against that individual's 0.759. The fit converged. The next prefix scores 0.760. One step on one realization is not a threshold.

On the archived roll, CoMDS goes from 0.789 at one candidate to 0.771 at six and 0.664 at 24, which is the Checkpoint 17E pattern.

On S-curve 44002, concatenation PCA is 0.808 at the epsilon-0.05 prefix (11 candidates), 0.822 on the full pool, and 0.844 at 20 candidates. Averaged-distance MDS is 0.808, 0.815, and 0.835 at those same sizes. Those peaks use the latent metric, so they are not a selector. They do show that the unrestricted gain over the tight prefix is not the last few candidates, and that epsilon 0.05 is not the best prefix on this roll.

Five new CoMDS fits hit the 300-iteration cap and are not converged: S-curve 44001 at 7 and 18 candidates, S-curve 44002 at 15, and S-curve 44003 at 11 and 12. The epsilon-0.05 and full-pool CoMDS scores used above are reused Checkpoint 17E fits, which did not hit the cap.

## Which candidates move the two S-curve wins

The two unrestricted fits that beat the oracle individual are tuned LoCoMDS on S-curve 44001 and concatenation PCA, together with averaged-distance MDS, on S-curve 44002.

The held-fixed cell is tau 0.001 and percentile 0.6, the cell Checkpoint 17E already selected. It was not searched again. The refit of the full pool matches that Checkpoint 17E embedding up to rotation and scale (maximum absolute coordinate difference 2e-16 after Procrustes), uses 111 iterations, and scores 0.818. Leave-one-out deltas below are membership changes at this fixed cell.

Removing either `0.01_0.9_0.npy` or `0_0.9_0.npy` drops the score by 0.068. Both are outside the epsilon-0.05 set (native-loss ranks 11 and 12). Their own balanced scores are 0.758 and 0.755, and their arc-length triplet accuracy is about 0.87, in line with the better candidates rather than with the worst. The drop is arc-length accuracy (about −0.10). Height does not move. Candidates at ranks 16 through 24 change the score by less than 0.001. The oracle-beating LoCoMDS result depends on a band of moderate-loss candidates just outside epsilon 0.05. It does not depend on the highest-loss candidates, and those moderate-loss candidates are not supplying the missing height.

On S-curve 44002, no single removal drops concatenation PCA below the oracle. Leave-one-out changes are between −0.007 and +0.009. The eleven Rashomon members are slightly helpful. The higher-loss members are slightly harmful to the full pool. The same pattern holds for averaged-distance MDS.

Adding the worst candidate alone to the Rashomon concatenation changes the geometry in the other direction. Balanced triplet accuracy goes from 0.808 to 0.823, arc-length accuracy falls from 0.928 to 0.908, and height accuracy rises from 0.549 to 0.566. The full pool is then arc 0.784 and height 0.631, at a balanced score of 0.822. Averaged-distance MDS and generalized Procrustes make the same trade (full-pool height about 0.63, arc about 0.77 to 0.78). Procrustes' full-pool balanced score, 0.805, is below its Rashomon score, 0.808. Higher-loss candidates move height up and arc down. Whether the balanced score rises depends on the aggregator. This is a description of these two realizations, not a rule for choosing candidates.

## Shared geometric errors

Frozen triplets, 4,000 per realization. A height triplet is recovered by every candidate about 33 to 37 percent of the time and by no candidate about 18 to 24 percent of the time. Mean candidate height accuracy is 0.56 to 0.61. An arc-length triplet is recovered by every candidate about 49 to 56 percent of the time and by no candidate about 2 to 4 percent of the time. Mean arc accuracy is 0.72 to 0.80 on the archived roll and 0.78 to 0.80 on the independent rolls.

Local neighborhoods are a sharper version of the same split. Mean recall of the true 10 height-neighbors is 0.08 to 0.11, and 76 to 88 percent of those neighbors appear in no candidate. Mean recall of the true 10 arc-neighbors is 0.22 to 0.29. The height failure is shared. It is not a claim that candidates never order height: a third of height triplets are recovered by every embedding. It is a claim that the local height neighborhood is missed by almost all of them.

CoMDS restriction on the independent Swiss rolls gains more arc-length triplets than it loses (gains 142, 126, and 197; losses 50, 38, and 58). Height is mixed (gains 81, 94, and 118; losses 111, 70, and 137). On the S-curves, restriction gains more height triplets than it loses (288 against 155, 244 against 79, 251 against 73). Arc-length is gained on the first two S-curves and slightly lost on the third (154 gained, 170 lost). Restriction does not repair the shared height-neighborhood failure. The triplets nobody recovers stay unrecovered: still missed after restriction is 1,597 to 1,803 height triplets out of 4,000.

## Sun's refined graphs

No new refit. The ambient 10-neighbor graph, the full-pool refinement, the Rashomon refinement, the weight-cutoff refinement, and the ten cardinality-matched random refinements were scored from saved `edges.npy` files.

Every refined graph is a single connected component with mean degree 10. Relative to the ambient graph, the refinements add and remove on the order of 700 to 1,100 edges. Latent arc-neighbor precision stays near the ambient graph, about 0.26 to 0.32. Height-neighbor precision stays about 0.07 to 0.11. Because each graph has 4,000 directed edges, precision and recall are the same number here.

The Rashomon graph has slightly higher arc precision and slightly lower height precision than the unrestricted graph and than the mean of the random graphs. Embedding quality does not follow that gap. On Swiss roll 44001 the restricted Sun embedding scores 0.730 and the unrestricted embedding scores 0.745, while the restricted graph has the higher arc precision. A more precise latent neighborhood in one coordinate is not a better embedding.

## InfoNCE reference loss

No new InfoNCE training. The 24 saved embeddings were scored on 20 shared PaCMAP reference draws, seeds 0, 1, 2, and 100 through 116, at temperature 0.5. Seed 0 reproduces the archived native loss to 1e-15, so the archived pairs are the right reference.

The median standard deviation of a candidate's loss across draws is 0.107, and the maximum is 0.199. The median standard deviation of a pairwise loss difference is 0.127. The epsilon-0.05 band on the seed-0 losses is 0.249, so the noise is a large fraction of the band.

Mean Jaccard overlap of the 20 epsilon-0.05 sets is 0.625, and the minimum is 0.25. The same candidate is the minimum in 9 of 20 draws, and that mode, `0.1_0.9_2.npy`, is not the seed-0 minimum, `0.01_0.9_2.npy`. Four candidates appear as the minimum at least once. The mean loss of the first 10 draws and the first 20 draws have the same argmin and different member sets (5 candidates, then 4). Two candidates are inside every draw (`0.01_0.9_2.npy` and `1_0.9_0.npy`). Many are inside none.

The frozen stability rule fails. InfoNCE remains unresolved for loss-restriction comparisons. Epsilon was not increased.

## Heterogeneous pool

The PaCMAP, UMAP, and InfoNCE files for Swiss roll 44001 share one `X` and one triplet file (SHA-256 prefix `2c88f0e05b4eebd7` for `X`). Row counts agree. Raw losses were not compared across objectives. InfoNCE was left out of the pool because its membership is unresolved. Meta-Spec, Sun, and Multi-SNE were not fit: those drivers do not take source weights. Concatenation PCA is uniform only and is marked not applicable on the balanced conditions.

Balanced triplet accuracy:

| Condition | What is pooled | CoMDS | Concatenation | Distance MDS |
| --- | --- | ---: | ---: | ---: |
| A, uniform | all 48 | 0.671 | 0.698 | 0.694 |
| B, uniform | epsilon 0.05 within each objective, 27 embeddings | 0.751 | 0.720 | 0.718 |
| C, objective-balanced | all 48 | 0.671 | not applicable | 0.694 |
| D, objective-balanced | the same 27 | 0.719 | not applicable | 0.713 |
| E, uniform | lowest native from each objective | 0.757 | 0.749 | 0.747 |
| E-trust, uniform | highest ambient trust from each objective | 0.740 | 0.740 | 0.741 |

The PaCMAP lowest-native individual on this roll scores 0.7665. Every heterogeneous aggregate is below it. Several beat the UMAP individual (0.722 lowest native, 0.723 highest trust) and still lose to the PaCMAP individual. Giving the two objectives equal total weight does not change the full-pool scores and lowers the restricted CoMDS score from 0.751 to 0.719. This is one realization and not a method.

## What still looks promising

Restriction relative to the full pool still helps CoMDS and several coordinate aggregators on the PaCMAP manifolds. The paths say the help is mostly the removal of the worse half of the pool. On the Swiss rolls that removal does not beat keeping the lowest-loss candidate. On one S-curve, a broad intermediate pool beats both the tight prefix and the full pool for concatenation and distance MDS, by trading arc-length accuracy for height accuracy. That peak was read off the latent metric.

The two oracle-beating unrestricted fits are different. Held-fixed LoCoMDS on S-curve 44001 needs a few moderate-loss candidates and moves arc-length accuracy. Concatenation and distance MDS on S-curve 44002 move height up and arc down, and no one candidate accounts for the change. Sun does not benefit from restriction because the refined graph does not become a much better latent neighborhood. InfoNCE loss-restriction is unresolved. Mixing PaCMAP and UMAP on this Swiss roll does not beat the better objective's own candidate.

## What a later simulation could touch

These are not designs. They are the comparisons that this checkpoint did not close.

- Do not choose an epsilon from these paths.
- Do not draw more InfoNCE references of this kind in the hope that membership settles. Twenty draws already miss the frozen rule, and the identity of the minimum moves. A later study would have to change the reference-loss estimator. Widening epsilon would hide the noise.
- One new S-curve realization, scored only with concatenation PCA and averaged-distance MDS and reported as arc length and height separately, would show whether the height-for-arc trade is repeated. No LoCoMDS search and no new objective.
- Sun's open question is why a refinement that replaces hundreds of edges leaves latent-neighbor precision near the ambient graph. That is a graph count, not another embedding comparison.
- Heterogeneous pooling lost to within-objective selection here. It is not a candidate method on the strength of this roll.

## Omitted

Gaussian pools were not given inclusion paths. Seeds 44004 and 44005 were not generated. No candidate was retrained. No Sun refit was launched, so Sun is unevaluated on nested sets that do not match a saved member list. No 81-cell LoCoMDS search was run, and the leave-one-out of tuned LoCoMDS was not retuned. Meta-Spec, Sun, and Multi-SNE were not fit on the heterogeneous pool. InfoNCE was not placed in that pool.
