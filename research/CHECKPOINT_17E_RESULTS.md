# Checkpoint 17E — independent validation and epsilon sensitivity

Checkpoint 17D is the accepted one-roll benchmark. On that archived Swiss roll, Rashomon restriction raised most aggregators, no aggregator beat the lowest-native-loss individual (balanced triplet accuracy 0.789), and Sun's graph refinement was worse after restriction. This checkpoint asks whether those three statements survive new data, other generators, other tolerances, and other base objectives. It does not propose a new aggregator.

The independent unit is the dataset realization. Three realizations are too few for a significance test. Each realization is reported, with the mean, the range, and the win count. Full precision is in `research/checkpoint17e/work/contrasts.csv` and `research/checkpoint17e/work/evaluation.csv`. Scores below are rounded to three decimals.

Seeds 44004 and 44005 were not run. Tuned LoCoMDS was run only on seed 44001, unrestricted and epsilon 0.05, for each dataset. Those cells were named in the protocol before any of those embeddings existed. Every other tuned cell is unevaluated. Unevaluated cells are missing, not zero. The fixed cell, tau 0.1 and percentile 0.5, is not the tuned procedure.

## Integrity

The branch starts at Checkpoint 17D commit `6a43dab`. The protocol in `research/CHECKPOINT_17E_PROTOCOL.md` was committed before any new intrinsic score.

The two Checkpoint 17D R processes that exited 1 had already written complete embeddings. Both were rerun from the frozen driver into `work/verification`. The cutoff tuned-LoCoMDS embedding and the Multi-SNE embedding on random draw 2 match the saved arrays with maximum absolute difference 0. Checkpoint 17D scores were not replaced.

The runner copies its scientific scripts into `work/frozen` at start and stops if a frozen file changes while it is running. A content-cache self-check passed: the same member bytes hit the cache, a singleton embedding-only method returns that member, and singleton Sun writes `NOT_APPLICABLE`. Reuse of a Checkpoint 17D fit requires the member files to be the same bytes, not the same filenames. An earlier filename-only copy was deleted before scoring and is recorded in `work/restarts.log`.

An iteration count of 300 is a cap hit. A cap hit is not recorded as convergence. Nine fits hit that cap. Two of them are fixed-cell LoCoMDS on a Rashomon pool: Swiss roll seed 44002 and S-curve seed 44003. Those two scores are reported and flagged. The primary CoMDS contrasts did not hit the cap. Multi-SNE often leaves `fit$iter` missing, so those fits are `cap_hit = unknown` and `converged = FALSE`.

Recorded fit time, cache copies excluded, is 27.1 hours. Multi-SNE is 11.2 hours, tuned LoCoMDS 5.7 hours, fixed-cell LoCoMDS 4.5 hours, and CoMDS 3.4 hours. Candidate training is 0.5 hours. Two Gaussian fits were slow outliers with low memory and no warning: Multi-SNE on the unrestricted pool of seed 44002 took 43 minutes, and Meta-Spec on random draw 1 took 39 minutes. The same methods usually finished in a few minutes. Peak worker memory stayed near 1.5 GB. The machine did not run out of memory.

## Epsilon sweep on the archived pool

The 24 Checkpoint 17C PaCMAP embeddings were not retrained. Tolerances are 0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, and infinity. This sweep is exploratory. Epsilon was not chosen from the latent scores, and 0.05 stayed the prespecified tolerance for the new realizations.

| epsilon | members | fraction | native loss range | mean Procrustes disagreement | mean neighborhood overlap |
| --- | --- | --- | --- | --- | --- |
| 0, 0.005, 0.01 | 1 | 0.04 | 2.117 to 2.117 | singleton | singleton |
| 0.02 | 4 | 0.17 | 2.117 to 2.157 | 0.335 | 0.737 |
| 0.05 | 6 | 0.25 | 2.117 to 2.185 | 0.291 | 0.729 |
| 0.10 | 14 | 0.58 | 2.117 to 2.325 | 0.378 | 0.660 |
| 0.25 and infinity | 24 | 1 | 2.117 to 2.557 | 0.306 | 0.586 |

The three tightest tolerances are the same embedding, weight 0 and seed 1. Every embedding-only aggregator returns that member unchanged (`method_applied = identity`). Its balanced triplet accuracy is 0.789, the Checkpoint 17D individual. Sun is not run on a singleton. Tuned LoCoMDS is the same identity on those three tolerances, because the 81-cell grid is not a one-member procedure. Tuned LoCoMDS is unevaluated at epsilon 0.02 and 0.10. At 0.05, 0.25, and infinity it reuses the Checkpoint 17D fits.

Balanced intrinsic triplet accuracy. Identity cells are the single member, not a fitted aggregate.

| method | 0.02 (4) | 0.05 (6) | 0.10 (14) | 0.25 and infinity (24) |
| --- | --- | --- | --- | --- |
| Sun refit | 0.717 | 0.697 | 0.711 | 0.735 |
| CoMDS | 0.760 | 0.771 | 0.663 | 0.664 |
| LoCoMDS, fixed cell | 0.754 | 0.753 | 0.688 | 0.689 |
| LoCoMDS, tuned, reused | unevaluated | 0.754 | unevaluated | 0.688 |
| one-shot Procrustes | 0.752 | 0.750 | 0.721 | 0.714 |
| generalized Procrustes | 0.751 | 0.750 | 0.712 | 0.708 |
| averaged-distance MDS | 0.754 | 0.746 | 0.695 | 0.703 |
| mean-affinity spectral | 0.692 | 0.698 | 0.695 | 0.659 |
| Meta-Spec kPCA | 0.719 | 0.716 | 0.662 | 0.662 |
| Meta-Spec UMAP | 0.742 | 0.728 | 0.758 | 0.727 |
| Multi-SNE | 0.745 | 0.741 | 0.740 | 0.720 |
| concatenation PCA | 0.754 | 0.750 | 0.698 | 0.707 |

CoMDS at epsilon 0.05 is 0.77125, the locked Checkpoint 17D value. On this one roll the CoMDS advantage is present at 4 and 6 members and gone at 14. That is not a reason to adopt 0.05. The new Swiss rolls below keep 15 members at the same prespecified tolerance, and they still show a smaller CoMDS gain. Cardinality on the archived roll does not determine the new rolls.

## Independent PaCMAP realizations

Same candidate grid as Checkpoint 17C: alignment weights `{0, 0.01, 0.05, 0.1, 0.5, 1, 5, 10}` and training seeds `{0, 1, 2}`. One pool per realization, reused for every condition. Epsilon 0.05 was not revised when a set was large. Random subsets match that count, ten draws, NumPy generator `data_seed`, shared across methods. The Checkpoint 17C seed-331 pilot is not one of these nine realizations.

| realization | retained at epsilon 0.05 | lowest-native file | lowest-native primary | highest-trust file | same embedding |
| --- | --- | --- | --- | --- | --- |
| Swiss 44001 | 15 of 24 | `0_0.9_1.npy` | 0.766 | `0.05_0.9_2.npy` | no |
| Swiss 44002 | 15 of 24 | `0_0.9_1.npy` | 0.776 | `0.01_0.9_0.npy` | no |
| Swiss 44003 | 15 of 24 | `0.01_0.9_1.npy` | 0.759 | `0_0.9_2.npy` | no |
| S-curve 44001 | 6 of 24 | `0.1_0.9_1.npy` | 0.797 | `0.01_0.9_2.npy` | no |
| S-curve 44002 | 11 of 24 | `0.01_0.9_1.npy` | 0.802 | `0.05_0.9_1.npy` | no |
| S-curve 44003 | 10 of 24 | `0.1_0.9_1.npy` | 0.798 | `0.1_0.9_1.npy` | yes |
| Gaussian 44001 | 22 of 24 | `0.05_0.9_1.npy` | 0.964 | `1_0.9_2.npy` | no |
| Gaussian 44002 | 18 of 24 | `0.01_0.9_2.npy` | 0.946 | `0.05_0.9_2.npy` | no |
| Gaussian 44003 | 19 of 24 | `0_0.9_1.npy` | 0.950 | `0.01_0.9_1.npy` | no |

The primary metric is balanced intrinsic triplet accuracy on the manifolds and size-weighted within-cluster trustworthiness at 10 neighbors on the mixtures. Lowest native loss and highest ambient trustworthiness pick the same embedding on one realization only. The oracle-best individual is a diagnostic and was not used to choose a method.

Reference-loss uncertainty on Swiss seed 44001 has median range 0.018 across the three pair sets. The epsilon band is 0.113. No candidate's range exceeds the band. Membership is using the seed-0 loss, as specified.

### Does restriction improve aggregation?

Restricted minus unrestricted, primary metric. A positive number is a higher score under restriction.

| method | Swiss, 3 seeds | S-curve, 3 seeds | Gaussian, 3 seeds |
| --- | --- | --- | --- |
| Sun refit | -0.014, -0.006, +0.004 (1/3, mean -0.006) | -0.003, -0.008, +0.020 (1/3, mean +0.003) | +0.000, +0.001, -0.001 |
| CoMDS | +0.013, +0.017, +0.028 (3/3, mean +0.019) | +0.051, +0.047, +0.053 (3/3, mean +0.050) | -0.000, +0.000, +0.001 |
| LoCoMDS, fixed cell | +0.031, +0.024, +0.038 (3/3, mean +0.031) | +0.095, +0.059, +0.082 (3/3, mean +0.079) | -0.000, +0.000, +0.001 |
| LoCoMDS, tuned, seed 44001 only | -0.005 | -0.017 | -0.000 |
| one-shot Procrustes | +0.021, +0.021, +0.040 (3/3) | +0.032, +0.004, +0.010 (3/3) | about 0 |
| generalized Procrustes | +0.021, +0.021, +0.040 (3/3) | +0.032, +0.003, +0.003 (3/3) | about 0 |
| averaged-distance MDS | +0.029, +0.028, +0.038 (3/3) | +0.020, -0.007, -0.012 (1/3) | about 0 |
| mean-affinity spectral | +0.064, +0.062, +0.059 (3/3) | +0.016, -0.003, +0.013 (2/3) | -0.010, +0.060, -0.005 |
| Meta-Spec kPCA | +0.023, +0.025, +0.016 (3/3) | -0.017, -0.029, -0.028 (0/3) | about +0.002 |
| Meta-Spec UMAP | -0.048, -0.005, +0.038 (1/3, mean -0.005) | -0.027, -0.022, -0.050 (0/3, mean -0.033) | about -0.001 |
| Multi-SNE | +0.088, +0.073, +0.070 (3/3, mean +0.077) | +0.074, +0.038, +0.066 (3/3, mean +0.060) | about 0 |
| concatenation PCA | +0.026, +0.026, +0.033 (3/3) | +0.024, -0.014, -0.010 (1/3) | about 0 |

Restriction improves CoMDS, fixed-cell LoCoMDS, both Procrustes methods, and Multi-SNE on all six manifold realizations. It does not improve Sun's refit: the Swiss mean is negative, and only one S-curve realization is positive. It does not improve Meta-Spec UMAP: zero of three S-curves, and the Swiss mean is about zero because seed 44001 drops by 0.048. Averaged-distance MDS and concatenation PCA gain on every new Swiss roll and lose on two of three S-curves. Tuned LoCoMDS, on the one prespecified seed, is worse after restriction on both manifolds.

The Gaussian differences for those methods are thousandths. Epsilon 0.05 retains 18, 19, or 22 of 24 candidates, so the restricted pool is almost the full pool. That contrast cannot show a restriction effect. The spectral embedding is the exception, and it is a poor embedding: within-cluster trustworthiness near 0.73 to 0.75 against about 0.95 for the individuals.

The Swiss seed 44002 and S-curve seed 44003 fixed-LoCoMDS Rashomon fits hit 300 iterations. Their gains are in the table and are not counted as converged fits. The other fixed-cell Rashomon gains, including the S-curve gains of +0.095 and +0.059, did not hit the cap.

Ambient trustworthiness moves with the triplet score for CoMDS on the S-curve (mean restriction gain +0.032) and barely moves on the Swiss roll (mean +0.003). Concatenation PCA gains ambient trust on every S-curve (mean +0.093) on the same realizations where its balanced triplet score falls on two seeds. The two metrics are not interchangeable. Sun's ambient trustworthiness is flat on all nine realizations.

### Does restriction beat a cardinality-matched random subset?

On the Swiss rolls, zero of ten random draws beat Rashomon CoMDS, fixed-cell LoCoMDS, either Procrustes method, averaged-distance MDS, spectral embedding, Meta-Spec kPCA, Multi-SNE, or concatenation PCA. Sun goes the other way: 10, 10, and 5 of ten random draws beat the Rashomon Sun refit. Meta-Spec UMAP is mixed: 10, 3, and 2 draws beat the Rashomon fit.

On the S-curves the random comparison is weaker. Rashomon CoMDS still beats the mean of the ten draws on all three seeds, but 3, 1, and 0 individual draws are higher. Fixed-cell LoCoMDS has 0, 5, and 4 draws above it. Sun has 9, 7, and 0. Meta-Spec UMAP has 10, 9, and 10: random subsets beat Rashomon UMAP on every S-curve draw that was counted at the top of that range, and on almost all of them otherwise.

On the mixtures the random subsets have 18 to 22 members. Draws above or below the Rashomon score differ by about 0.001. That is not evidence for or against restriction.

Tuned LoCoMDS has no random-subset comparison. That cell was left unevaluated on purpose.

### Do other aggregators beat Sun's matched-pool refit?

On all six manifold realizations, Rashomon CoMDS, fixed-cell LoCoMDS, both Procrustes methods, averaged-distance MDS, and concatenation PCA score higher than the Rashomon Sun refit. The CoMDS margin is +0.026, +0.028, and +0.021 on the Swiss rolls and +0.048, +0.041, and +0.043 on the S-curves. Multi-SNE beats Sun on all three Swiss rolls and on two of three S-curves. Meta-Spec kPCA and the spectral embedding lose to Sun on all six manifold realizations. Meta-Spec UMAP loses to Sun on the S-curves and on Swiss seed 44001, and beats Sun on Swiss seeds 44002 and 44003.

On the mixtures the coordinate methods beat Sun by about 0.004 to 0.010 on within-cluster trustworthiness. The spectral embedding loses by about 0.20.

Beating Sun is not the same as beating a strong individual. The next section is that comparison.

### Can aggregation beat strong individual selection?

On the three new Swiss rolls, no restricted aggregator beats the lowest-native-loss individual. The closest calls are Multi-SNE on seed 44001 (0.766 against 0.766, short by 0.001) and CoMDS (0.757, 0.772, and 0.749 against 0.766, 0.776, and 0.759). CoMDS is below that individual by 0.010, 0.004, and 0.010. CoMDS does beat the mean of the Rashomon members it was given, by 0.012, 0.010, and 0.003. The gain over the inputs is small, and the best input is still better than the aggregate.

On the S-curves several restricted coordinate methods sit just above the lowest-native individual: CoMDS by +0.003, +0.006, and -0.001. The same methods sit on the highest-trust individual within 0.005. Two unrestricted fits go further, and restriction removes the gain. On S-curve seed 44001, unrestricted tuned LoCoMDS scores 0.818. The oracle individual on that roll is 0.805 and the lowest-native individual is 0.797. The selected cell is tau 0.001 and percentile 0.6, it did not hit the iteration cap, and no other cell in that grid hit the cap. The restricted tuned fit on the same roll is 0.801. On S-curve seed 44002, unrestricted concatenation PCA scores 0.822 and unrestricted averaged-distance MDS scores 0.815, against a lowest-native individual of 0.802 and an oracle of 0.814. The restricted versions of those two methods score 0.808. These are single realizations. They are the cases in this study where an aggregator exceeds the best individual, and they are unrestricted fits.

On the mixtures, restricted CoMDS exceeds the lowest-native individual's within-cluster trustworthiness by about +0.003, +0.002, and -0.001, and does not exceed the highest-trust individual. The metric already sits near 0.95 to 0.97 for any reasonable embedding.

### Geometry the balanced score does not show

On the S-curve, arc length differs from the generating parameter by a shift, so arc-length triplet accuracy and parameter triplet accuracy match. On the Swiss roll they differ. For Rashomon CoMDS the arc-length scores are 0.859, 0.881, and 0.874, and the parameter scores are 0.856, 0.882, and 0.873.

Height triplet accuracy stays near 0.53 to 0.56 while arc-length triplet accuracy for the coordinate methods is about 0.85 to 0.93. The long direction of the sheet is partly recovered. The height direction is not. That is the same negative finding as Checkpoint 17D, on six new manifold realizations. Spectral embeddings are worse on both: neighborhood overlap near 0.40 and Procrustes error near 0.7, with ambient trustworthiness still near 0.90. Trustworthiness is not intrinsic recovery.

On S-curve seed 44001 the restricted CoMDS, fixed LoCoMDS, both Procrustes methods, averaged-distance MDS, and concatenation PCA agree up to a rigid alignment. Pairwise Procrustes RMSE among them is below 0.001, while raw coordinates still differ because of rotation and scale. One-shot and generalized Procrustes differ by a maximum absolute coordinate of 0.0005. The tied balanced score of 0.800 is one geometry, not six independent solutions. Sun, Multi-SNE, Meta-Spec, and the spectral embedding are different embeddings.

On the mixtures, neighborhood purity is about 0.98 for CoMDS and for the spectral embedding. k-means adjusted Rand index stays above 0.93 for CoMDS and falls to 0.46 and 0.42 for the spectral embedding on seeds 44002 and 44003. The Spearman correlation of the three between-centroid distances is -0.5 for the spectral embedding on all three seeds and 0.5 or 1.0 for CoMDS. With three pairs that correlation only takes those values. Label purity is not cluster geometry.

## Parametric UMAP and InfoNCE

One shared Swiss roll, seed 44001, the same `X` as the PaCMAP block. Parametric CNE, Adam, 200 epochs, 15 neighbors, trainer temperature 0.5, PCA supervision, the same numeric weights and the same three training seeds. The first fit of each objective took about 7 seconds, under the 300-second stop, so all 24 candidates were trained. Tuned LoCoMDS was not run. Losses are not compared across PaCMAP, UMAP, and InfoNCE. A weight of 1 is not the same alignment strength under each objective.

UMAP native loss is about 0.60. The median range across the three pair sets is 0.0048 and the maximum is 0.0092. The epsilon band is 0.030. No candidate's range exceeds the band. Epsilon 0.05 retains 12 of 24.

| UMAP method | restricted | unrestricted | difference |
| --- | --- | --- | --- |
| Sun refit | 0.726 | 0.733 | -0.007 |
| CoMDS | 0.658 | 0.665 | -0.008 |
| LoCoMDS, fixed cell | 0.694 | 0.682 | +0.013 |
| both Procrustes | 0.676 and 0.674 | 0.670 and 0.667 | about +0.007 |
| averaged-distance MDS | 0.678 | 0.667 | +0.012 |
| concatenation PCA | 0.678 | 0.668 | +0.010 |
| mean-affinity spectral | 0.656 | 0.686 | -0.030 |
| Meta-Spec kPCA | 0.665 | 0.655 | +0.010 |
| Meta-Spec UMAP | 0.754 | 0.756 | -0.002 |
| Multi-SNE | 0.735 | 0.740 | -0.005 |

The lowest-native UMAP individual scores 0.722. The highest-trust individual scores 0.723. Unrestricted Meta-Spec UMAP scores 0.756, unrestricted Multi-SNE scores 0.740, and unrestricted Sun scores 0.733. Those three beat both individuals. Restriction does not produce the gain. It lowers Sun, CoMDS, the spectral embedding, Meta-Spec UMAP, and Multi-SNE. This is one exploratory pool.

InfoNCE native loss is about -4.97 at temperature 0.5. The median range across pair sets is 0.31 and the maximum is 0.48. The epsilon band is 0.25. Eighteen of 24 candidates move by more than that band when the pair set changes. Membership still uses the seed-0 loss. Temperature 1.0, which does not choose members, has the same minimizer and a Spearman rank correlation of 0.64 with the temperature-0.5 loss. Twenty of 24 ranks change. Epsilon 0.05 retains 7 of 24, and that set is not stable under the reference pairs.

| InfoNCE method | restricted | unrestricted | difference | random draws above restricted |
| --- | --- | --- | --- | --- |
| Sun refit | 0.720 | 0.710 | +0.009 | 6 of 10 |
| CoMDS | 0.654 | 0.667 | -0.013 | 9 of 10 |
| LoCoMDS, fixed cell | 0.666 | 0.686 | -0.020 | 9 of 10 |
| one-shot Procrustes | 0.650 | 0.681 | -0.031 | 8 of 10 |
| generalized Procrustes | 0.650 | 0.681 | -0.030 | 10 of 10 |
| averaged-distance MDS | 0.642 | 0.680 | -0.039 | 10 of 10 |
| concatenation PCA | 0.648 | 0.684 | -0.037 | 10 of 10 |
| Meta-Spec kPCA | 0.640 | 0.670 | -0.030 | 9 of 10 |
| Meta-Spec UMAP | 0.739 | 0.757 | -0.018 | 8 of 10 |
| Multi-SNE | 0.724 | 0.724 | -0.000 | 3 of 10 |
| mean-affinity spectral | 0.664 | 0.662 | +0.003 | 1 of 10 |

The lowest-native InfoNCE individual scores 0.676. The highest-trust individual scores 0.712. Unrestricted Meta-Spec UMAP scores 0.757. Restricted Meta-Spec UMAP scores 0.739, restricted Multi-SNE scores 0.724, and restricted Sun scores 0.720. Those beat both individuals. CoMDS and the coordinate averages do not, and restriction makes them worse than a random subset of the same size. The weight-cutoff pool, which is a different subset, scores 0.768 for Multi-SNE and 0.758 for Meta-Spec UMAP. That comparison was prespecified and is not a selected winner.

The UMAP and InfoNCE blocks are one realization each. They say that a later replication should not assume the PaCMAP pattern, and that InfoNCE membership needs a stabler reference loss before that replication is worth running.

## What carries forward from Checkpoint 17D

These statements held on the new manifold realizations.

- CoMDS, fixed-cell LoCoMDS, Procrustes, and Multi-SNE score higher on the epsilon-0.05 pool than on the full pool.
- On the Swiss rolls, those Rashomon fits also beat cardinality-matched random subsets, with no random draw above them.
- Sun's refit does not improve under restriction. On the Swiss rolls, random subsets beat the Rashomon Sun refit.
- No Swiss-roll aggregator beats the lowest-native-loss individual.
- Height is not recovered. Arc-length triplet accuracy can look strong while height stays near one half.
- Meta-Spec UMAP and the spectral embedding are not helped by restriction in any consistent way. The spectral embedding remains a poor intrinsic embedding even when ambient trustworthiness and label purity look acceptable.

These statements did not hold as general claims.

- The archived "six members at epsilon 0.05" is not the Swiss-roll norm. The three new Swiss rolls retain 15.
- The archived CoMDS margin of +0.107 over unrestricted aggregation shrinks to about +0.019 on the new Swiss rolls and is about +0.050 on the S-curves.
- "No aggregator beats the best individual" is false for two unrestricted S-curve fits: tuned LoCoMDS on seed 44001 and concatenation PCA on seed 44002. Restriction removes both of those gains. Neither case is a method to deploy from one realization.
- Averaged-distance MDS and concatenation PCA do not gain from restriction on two of three S-curves.
- On parametric UMAP and InfoNCE, restriction does not help CoMDS, and Meta-Spec UMAP beats the best individual with or without restriction. InfoNCE reference loss is too unstable for the epsilon rule as written.

The Gaussian mixture does not adjudicate restriction. Epsilon 0.05 barely changes the pool, and within-cluster trustworthiness is already high for the coordinate methods.

## Limits

Three seeds per generator, synthetic data only, and n of 400 or 600. The evaluation triplets are frozen inside each realization and are not a sample size for a test. Tuned LoCoMDS covers one seed per dataset and no random subsets. Two fixed-cell Rashomon fits hit the iteration cap. Several S-curve coordinate methods are the same embedding up to alignment, so a tied score is one result. The Gaussian primary metric does not move. InfoNCE membership moves when the reference pairs change. Seeds 44004 and 44005 are still unevaluated. No real image dataset was added.

## What should be run next

Keep epsilon 0.05 as the prespecified tolerance until a new tolerance is declared before looking at latent scores. Do not pick one from the archived curve.

Repeat CoMDS and fixed-cell LoCoMDS against the lowest-native individual and against Sun, on more manifold realizations, at this same epsilon. The open question is the Swiss-roll gap of about 0.01 under the best individual, not a new aggregator.

Treat the two unrestricted S-curve wins over the oracle as fragile until they appear on another seed under the same prespecified cell. The tuned S-curve win used tau 0.001 and percentile 0.6. That cell was selected by adjusted LCMC on that pool. It is not a frozen cell.

For a Gaussian test of restriction, choose a tighter tolerance, or a different primary metric, before seeing the scores. Within-cluster trustworthiness at epsilon 0.05 will stay flat.

Before an InfoNCE replication, replace or bound the reference loss. Eighteen of 24 candidates already move by more than the membership band. A UMAP replication can use the same rule: the pair-set ranges sat inside the band, and the interesting result is that Meta-Spec UMAP beat the individuals while restriction did not help.

No new REDR aggregator follows from this checkpoint.

The run used Python 3 with PyTorch 2.15.0+cpu, NumPy 2.2.6, scikit-learn 1.10.0, and pandas 2.2.3, and R 4.3.3. PaCMAP and CNE came from the existing RashomonDR checkout and the isolated virtualenv. coMDS, uwot, and multiSNE came from the existing manuscript library. Neither upstream tree was edited.
