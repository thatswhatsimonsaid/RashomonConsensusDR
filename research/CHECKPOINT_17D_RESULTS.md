# Checkpoint 17D — archived Swiss-roll aggregation

One Swiss roll, the Checkpoint 17C candidate pool, and the frozen 4,000 evaluation triplets. The 24 PaCMAP embeddings were not retrained. This is one dataset realization. It is not a general ranking of aggregators and it is not evidence that Rashomon restriction helps in general.

The primary metric is balanced intrinsic triplet accuracy. Arc triplet accuracy and height triplet accuracy are reported beside it. The balanced score weights the parameter directions equally. It is not an arc-length score. Isometric triplet accuracy is the arc-length version and is stored in `work/evaluation.csv`. No test treats the 4,000 triplets as independent replications.

The selectable individual is the weight-0, seed-1 embedding. Its native loss is the minimum in the pool, its ambient trustworthiness is the maximum, and its balanced triplet accuracy is 0.789. Those three labels are the same embedding. The oracle is that same point and was not used to choose a method or a subset.

## Pools

| condition | membership | what was fit |
| --- | --- | --- |
| unrestricted | all 24 candidates | every aggregator |
| rashomon | the six embeddings with native loss at most 1.05 times the minimum | every aggregator. CoMDS and both LoCoMDS embeddings are the Checkpoint 17C files |
| cutoff | the six embeddings with alignment weight at most 0.01 | every aggregator. The Sun refit is the Checkpoint 17C released cutoff pipeline |
| random_00 to random_09 | ten draws of six, NumPy generator 17017, then sorted into candidate order | every aggregator except tuned LoCoMDS, which uses only the first three draws |

Draws 0, 1, and 2 are the shared draws. Tuned LoCoMDS stays on those three draws. The other methods also ran draws 3 through 9, because each of those methods finished a six-embedding fit in under 60 seconds. Meta-Spec's first attempt did not, for the reason in the failures section. After the helper was sourced, a six-embedding Meta-Spec fit took 3.1 seconds, and draws 3 through 9 were run.

## Which aggregator scores highest on this pool

On the six loss-selected embeddings, CoMDS is the highest aggregator at 0.771. Tuned LoCoMDS and the Checkpoint 17C cell applied unchanged are both 0.7545. The historical cell, tau 0.1 and percentile 0.5, is 0.753. Generalized Procrustes is 0.750, one-shot Procrustes is 0.750, and concatenation PCA is 0.750. The Sun matched-pool refit mean is 0.697.

On all 24 embeddings the order changes. The Sun refit mean is 0.735, Meta-Spec UMAP is 0.727, and Multi-SNE is 0.720. CoMDS falls to 0.664. Tuned LoCoMDS is 0.689. Spectral embedding is 0.659.

On the weight cutoff, Meta-Spec UMAP is 0.761. That is the highest score on that pool and the second-highest aggregation score in the study. It is still below CoMDS on the loss subset and below the best individual.

Balanced intrinsic triplet accuracy:

| method | unrestricted | rashomon | cutoff | random mean |
| --- | --- | --- | --- | --- |
| sun refit, mean of seeds 0, 1, 2 | 0.735 | 0.697 | 0.717 | 0.719 (n=10) |
| CoMDS | 0.664 | 0.771 | 0.661 | 0.679 (n=10) |
| LoCoMDS, retuned on that subset | 0.689 | 0.7545 | 0.680 | 0.691 (n=3) |
| LoCoMDS, historical cell | 0.689 | 0.753 | 0.686 | 0.691 (n=10) |
| LoCoMDS, tau 10, percentile 0.4, not retuned | 0.688 | 0.7545 | 0.680 | 0.688 (n=10) |
| generalized Procrustes | 0.708 | 0.750 | 0.728 | 0.708 (n=10) |
| one-shot Procrustes | 0.714 | 0.750 | 0.720 | 0.703 (n=10) |
| averaged-distance MDS | 0.703 | 0.746 | 0.685 | 0.701 (n=10) |
| mean-affinity spectral | 0.659 | 0.698 | 0.649 | 0.670 (n=10) |
| Meta-Spec kPCA | 0.662 | 0.716 | 0.666 | 0.674 (n=10) |
| Meta-Spec UMAP | 0.727 | 0.729 | 0.761 | 0.724 (n=10) |
| Multi-SNE | 0.720 | 0.741 | 0.727 | 0.711 (n=10) |
| concatenation PCA | 0.707 | 0.750 | 0.693 | 0.703 (n=10) |

The rashomon column for CoMDS, tuned LoCoMDS, the historical cell, and the Sun refit matches the Checkpoint 17C pilot. On that subset the tau-10, percentile-0.4 embedding is the tuned embedding, so those two rows are the same file.

## Restriction against the full pool

Rashomon aggregation minus unrestricted aggregation, on the balanced triplet score:

| method | difference |
| --- | --- |
| CoMDS | +0.107 |
| LoCoMDS, tau 10 and percentile 0.4 held fixed | +0.067 |
| LoCoMDS, retuned separately on each pool | +0.066 |
| LoCoMDS, historical cell held fixed | +0.064 |
| Meta-Spec kPCA | +0.054 |
| concatenation PCA | +0.043 |
| averaged-distance MDS | +0.043 |
| generalized Procrustes | +0.042 |
| mean-affinity spectral | +0.039 |
| one-shot Procrustes | +0.037 |
| Multi-SNE | +0.021 |
| Meta-Spec UMAP | +0.002 |
| Sun refit | -0.038 |

Twelve aggregators score higher on the loss subset than on all 24 candidates. The Sun refit scores lower. Meta-Spec UMAP barely moves. The LoCoMDS gain is almost the same when the cell is held fixed, so that gain is not produced by retuning on the restricted pool. On the full pool the retuned cell (tau 10, percentile 0.3) scores 0.689 and the historical cell scores 0.689.

## Restriction against random subsets of six

The loss subset's own members average 0.756. The ten random subsets' members average between 0.697 and 0.723. The loss subset is a stronger collection of individuals than these random draws.

Rashomon aggregation minus the mean of the random-subset aggregations:

| method | difference | random draws above the Rashomon score |
| --- | --- | --- |
| CoMDS | +0.093 | 0 of 10 |
| LoCoMDS, held-fixed pilot cell | +0.067 | 0 of 10 |
| LoCoMDS, retuned | +0.063 | 0 of 3 |
| LoCoMDS, historical cell | +0.062 | 0 of 10 |
| concatenation PCA | +0.047 | 0 of 10 |
| one-shot Procrustes | +0.047 | 0 of 10 |
| averaged-distance MDS | +0.044 | 0 of 10 |
| generalized Procrustes | +0.042 | 0 of 10 |
| Meta-Spec kPCA | +0.042 | 0 of 10 |
| Multi-SNE | +0.030 | 1 of 10 |
| mean-affinity spectral | +0.027 | 1 of 10 |
| Meta-Spec UMAP | +0.004 | 4 of 10 |
| Sun refit | -0.022 | 10 of 10 |

For CoMDS, both LoCoMDS cells, both Procrustes means, distance MDS, concatenation PCA, and Meta-Spec kPCA, the loss subset is above every completed random draw. For the Sun refit, every random draw is above the loss-subset refit. The highest random Sun mean is 0.736. The highest random Multi-SNE score is 0.757, above the loss-subset Multi-SNE score of 0.741.

Aggregation minus the mean of the candidates in the same subset separates a better pool from a useful combination. On the loss subset, CoMDS is 0.016 above its members. Every other aggregator on that subset is at or below the member mean. Tuned LoCoMDS is 0.001 below it. On the random draws, CoMDS averages 0.031 below the members it received, and it is below them on the full pool by 0.045 and on the weight cutoff by 0.073. The large CoMDS gap between the loss subset and the random subsets is both a better set of inputs and a change in the sign of the aggregation effect.

Meta-Spec UMAP and the Sun refit move the other way. UMAP is 0.017 above the mean unrestricted candidate and 0.027 above the mean cutoff candidate, and 0.027 below the mean loss-subset member. The Sun refit is 0.026 above the mean unrestricted candidate and 0.058 below the mean loss-subset member.

## Strong individual baselines

| baseline | balanced triplet |
| --- | --- |
| lowest native loss, also highest trustworthiness, also the oracle | 0.789 |
| mean of the six loss-subset members | 0.756 |
| mean of the three unaligned embeddings | 0.748 |
| ambient-graph refit, mean of three seeds | 0.746 |
| mean of all 24 candidates | 0.709 |

No aggregation in any condition reaches 0.789. The closest is CoMDS on the loss subset, 0.018 below that individual. CoMDS is 0.074 above the Sun matched-pool refit, which is the Checkpoint 17C comparison, and 0.016 above the mean loss-subset member.

The unrestricted Sun refit's three seeds score 0.699, 0.768, and 0.738. Seed 1 is close to the best individual. The reported Sun score is the mean of the three seeds. The seed was not chosen by native loss or trustworthiness of the refit, and it is not a selected result.

Height triplet accuracy for the best individual is 0.551. Unrestricted tuned LoCoMDS scores 0.632 on height and 0.649 on arc. Unrestricted CoMDS scores 0.562 on height and 0.716 on arc. The best individual's arc score is 0.890, and loss-subset CoMDS scores 0.880 on arc. A higher height score with a much lower arc score is not recovery of the sheet. Arc accuracy is the coordinate that tracks the balanced score. Loss-subset secondary scores:

| method | arc | height | neighborhood | Procrustes error | trustworthiness | continuity |
| --- | --- | --- | --- | --- | --- | --- |
| best individual | 0.890 | 0.551 | 0.706 | 0.466 | 0.996 | 0.997 |
| CoMDS | 0.880 | 0.538 | 0.698 | 0.528 | 0.994 | 0.996 |
| tuned LoCoMDS | 0.824 | 0.555 | 0.699 | 0.578 | 0.990 | 0.996 |
| generalized Procrustes | 0.868 | 0.529 | 0.675 | 0.594 | 0.977 | 0.995 |
| concatenation PCA | 0.868 | 0.529 | 0.691 | 0.579 | 0.986 | 0.995 |
| Multi-SNE | 0.858 | 0.519 | 0.688 | 0.646 | 0.992 | 0.989 |
| Meta-Spec UMAP | 0.804 | 0.543 | 0.649 | 0.610 | 0.992 | 0.984 |
| Meta-Spec kPCA | 0.860 | 0.505 | 0.563 | 0.632 | 0.950 | 0.987 |
| mean-affinity spectral | 0.812 | 0.514 | 0.418 | 0.709 | 0.879 | 0.967 |
| Sun refit mean | 0.771 | 0.550 | 0.639 | 0.639 | 0.986 | 0.990 |

The galleries use latent `t` as the color and equal aspect. Loss-subset CoMDS is a hook, not the unfolded rectangle of the latent coordinates. The unrestricted CoMDS hook collapses. Spectral embeddings are torn on both pools. Meta-Spec UMAP leaves isolated fragments on both pools, including the cutoff fit that scores 0.761. Ambient trustworthiness stays high for most of these shapes. The spectral loss-subset embedding is the exception, at 0.879, and its neighborhood preservation is 0.418.

## LoCoMDS selection

Each grid has 81 cells. The selected cell is the top adjusted-LCMC cell on every subset. The number of cells within 0.005 of that score is 27 on the loss subset, 19 on the full pool, 22 on the cutoff, 36 on draw 0, 9 on draw 1, and 24 on draw 2. The selected cell is not a sharp peak.

| subset | selected tau | percentile | selected iterations | cells that hit 300 iterations | seconds |
| --- | --- | --- | --- | --- | --- |
| rashomon, reused | 10 | 0.4 | 39 | 13 in the Checkpoint 17C grid | 1177 |
| unrestricted | 10 | 0.3 | 44 | 9 | 1797 |
| cutoff | 5 | 0.3 | 200 | 1 | 1718 |
| random_00 | 0.001 | 0.8 | 72 | 16 | 2117 |
| random_01 | 10 | 0.2 | 289 | 9 | 1189 |
| random_02 | 10 | 0.2 | 29 | 9 | 1972 |

The selected cell itself did not hit the iteration cap. Draw 1's selected cell stopped at 289 of 300. Stars on `locomds_selection.png` mark every cell tied for the top score. The fit uses the first of those ties in the manuscript order. On draw 0 that cell is tau 0.001 and percentile 0.8, and several small values of tau at percentile 0.8 share the score. Each panel has its own color scale.

Holding the cell fixed does not reproduce the restriction effect as a tuning artifact. The historical cell gains 0.064 from the loss subset relative to the full pool. Retuning gains 0.066. On the full pool, retuning does not beat the historical cell.

## Iteration caps and warnings

CoMDS on random draw 2 reached 300 iterations and wrote `Iteration limit reached`. The historical cell and the held-fixed pilot cell did the same on random draw 8. Every completed Multi-SNE fit printed epoch 300, which is `max_iter`. The fit object did not return an iteration count, so the cap is taken from that log. The nine or sixteen LoCoMDS warnings in each grid are the same iteration-limit message, and the texts are in `warnings.txt`.

Mean-affinity spectral embedding found one connected component and no isolated points on every subset. Generalized Procrustes converged in 4 to 12 iterations, with the root-mean-square change of the mean below 1e-8. One-shot Procrustes is a single alignment to the first view.

## Cost

Recorded seconds, summed across the subsets that have a record. The loss-subset pilot cell is the tuned embedding, so its 1177 seconds are counted once, under tuned LoCoMDS.

| method | fits with a time | sum of seconds | notes |
| --- | --- | --- | --- |
| tuned LoCoMDS | 6 grids | 9970 | two workers. The 24-view grid took 1797 seconds. Worker RSS peaked at 1.3 GB and 1.0 GB |
| Multi-SNE | 13 | 649 | 159 seconds on 24 views, about 40 seconds on six |
| held-fixed pilot cell | 12 | 599 | the loss subset is not a separate fit |
| Sun refit | 11 subsets | 357 | three seeds each, uncontended. The loss subset and the cutoff reuse the Checkpoint 17C refits and have no separate uncontended time |
| CoMDS | 13 | 316 | 59 seconds on 24 views. Draw 2 hit the iteration cap |
| historical LoCoMDS cell | 13 | 248 | |
| Meta-Spec, both products | 13 | 38 | 4.8 seconds on 24 views |
| five Python aggregators | 13 each | under 3 | one process. VmHWM was 251 MB and is not a per-method allocation |

The R driver high-water mark was about 0.2 GB. The worker high-water mark during the 24-view grid was 1.3 GB. No job was killed for memory. Checkpoint 17C's nine Sun refits took 853 seconds because they shared the machine with a grid. The uncontended three-seed refits here are about 30 seconds for a subset.

## Failures and unevaluated cells

Tuned LoCoMDS was not run on random draws 3 through 9. Those seven cells are unevaluated by the budget rule, not failed. The heatmap marks the random column of that row with n=3.

Meta-Spec failed on the first attempt because `ensemble_metaspec` lives in `methods-utils.R` and the driver had sourced only `methods.R`. No embedding was written. The rerun sourced the helper and produced kPCA and UMAP for all 13 subsets.

The cutoff tuned-LoCoMDS process and the Multi-SNE process for draw 2 exited with status 1 after writing a complete 400-by-2 embedding. The log line is a parse fragment from editing `run_r.R` while the process was open. Those embeddings are scored. The log is kept.

`nrow(dist)` was null for the unrestricted and cutoff grids, so the distinct-point threshold printed as `numeric(0)`. The selected embeddings are not collapsed, and they are the top adjusted-LCMC cells. Later grids passed the threshold 4 explicitly. Details are in `CHECKPOINT_17D_METHODS.md`.

Python peak memory is a process high-water mark. Sun's reused loss-subset and cutoff refits do not have an uncontended memory record. R peak memory in `record.txt` is the driver, not the workers. Worker RSS is in `work/memory_samples.log`.

## What this one roll supports

On this pool, CoMDS on the loss subset is the best aggregation, and it is the only aggregation that beats the mean of the candidates it was given. It does not beat the individual that native loss and trustworthiness already select. The same CoMDS procedure is below the mean of the candidates when the pool is all 24 embeddings, the weight cutoff, or a random six.

Rashomon restriction raises most embedding-combination methods relative to the full pool and relative to random sixes. It lowers the Sun refit. Meta-Spec UMAP is nearly unchanged by the loss restriction and scores highest on the weight cutoff. Retuning LoCoMDS does not account for the restriction gap.

None of these statements is a claim about a new Swiss roll, an S-curve, or a Gaussian mixture. The replication proposal is `CHECKPOINT_17D_REPLICATION.md`. It is not started.
