# Checkpoint 17C — Swiss-roll pilot

One Swiss roll, 400 points, the candidate pool in `CHECKPOINT_17C_CANDIDATES.md`. The primary Rashomon subset has six embeddings under the prespecified rule `L <= L_min * 1.05`. That same subset is the input to CoMDS, to the 81-cell LoCoMDS selector, and to the matched-pool graph refit. The released weight cutoff, `weight <= 0.01`, is a separate six-embedding baseline. No tolerance was changed after seeing triplet scores. No new aggregator was added. This pilot is one draw. It is not evidence that either consensus method is generally better.

The primary metric is balanced intrinsic triplet accuracy on 4000 triplets drawn once from NumPy generator 331 and then frozen. Balancing gives latent `t` and latent height equal variance. Isometric triplet accuracy is dominated by arc length. Ambient trustworthiness scores the rolled coordinates. A high ambient score is preservation of the spiral, not recovery of the rectangle.

## What was fit

- Twenty-four PCA-aligned parametric PaCMAP candidates.
- Sun's released cutoff refit, using `experiment_2.py` scoring on the six embeddings with weight at most 0.01. The 50-neighbor graph is seed 2's, because the released loop overwrites that variable and keeps the last seed. The refit uses `label_weight = 0`, zero PCA supervision, and seeds 0, 1, and 2.
- The same scorer and refit on the six loss-selected members. This is a matched-pool adaptation. It is not the released pipeline.
- An ambient-graph refit with the same constructor and the same three seeds. The neighbor edges are seed 2's original 10-neighbor pairs, passed through `generate_pair`, rather than the scored edges.
- CoMDS on the six loss-selected embeddings: manuscript `fit_comds`, 300 iterations, tolerance `1e-6`, package `weightlam` 0. Stress 0.151, 195 iterations, 36.6 seconds.
- LoCoMDS on those six, the manuscript 81-cell grid and `fit_locomds` walk, tuned on the scaled ambient `X`. Two multisession workers. The selected cell is tau 10, percentile 0.4. One cell holds the top adjusted-LCMC score, 0.760. The next cell, tau 5 and percentile 0.4, scores 0.759. Stress 0.106, 39 iterations, 1177 seconds.
- The historical fixed cell, tau 0.1 and percentile 0.5, `weightlam` 0. Selection score 0.756. Stress 0.170, 57 iterations, 10.8 seconds.

`fit_locomds` printed a distinct-point threshold of 4, which is `0.01 * n`. An independent count finds at least 366 distinct rounded coordinates on each axis of every cell. The manuscript selection already passes that check, so no adapted embedding was substituted. Thirteen cells, all with percentile 0.1 or 0.2 and tau at most 1, stopped at the 300-iteration cap. The selected cell and the historical cell both stopped earlier. The run also reported 13 warnings; their text was not captured. Twenty-seven of the 81 cells lie within 0.005 of the best selection score. The heatmap is `locomds_heatmap.png`. The star is tau 10, percentile 0.4. The circle is the historical cell.

Latent coordinates and classification accuracy were not used to choose ε or the LoCoMDS cell.

## Comparison

Balanced intrinsic triplet accuracy, then the secondary scores. Native loss is the terminal PaCMAP objective on the seed-0 pair set. It is comparable for the PaCMAP-trained rows, which have coordinate RMS near 8. CoMDS has RMS 0.70 and tuned LoCoMDS has RMS 2.22, so their native-loss entries are a different scale and are not read as PaCMAP optimality.

| embedding | balanced triplet | isometric triplet | arc | height | intrinsic neighbors | Procrustes to balanced latent | ambient trust | ambient continuity | max adjusted LCMC | native |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unaligned seed 0 | 0.702 | 0.700 | 0.679 | 0.610 | 0.653 | 0.629 | 0.965 | 0.993 | 0.715 | 2.278 |
| unaligned mean | 0.748 | 0.830 | 0.814 | 0.564 | 0.682 | 0.561 | 0.983 | 0.996 | 0.746 | 2.194 |
| lowest native loss | 0.789 | 0.908 | 0.890 | 0.551 | 0.706 | 0.466 | 0.996 | 0.997 | 0.779 | 2.117 |
| highest ambient trust | 0.789 | 0.908 | 0.890 | 0.551 | 0.706 | 0.466 | 0.996 | 0.997 | 0.779 | 2.117 |
| Rashomon member mean | 0.756 | 0.855 | 0.838 | 0.551 | 0.689 | 0.596 | 0.991 | 0.996 | 0.761 | 2.156 |
| oracle individual | 0.789 | 0.908 | 0.890 | 0.551 | 0.706 | 0.466 | 0.996 | 0.997 | 0.779 | 2.117 |
| cutoff refit mean | 0.717 | 0.785 | 0.777 | 0.561 | 0.639 | 0.614 | 0.986 | 0.990 | 0.691 | 2.303 |
| matched-pool refit mean | 0.697 | 0.778 | 0.771 | 0.550 | 0.639 | 0.639 | 0.986 | 0.990 | 0.690 | 2.288 |
| ambient-graph refit mean | 0.746 | 0.836 | 0.821 | 0.556 | 0.684 | 0.557 | 0.983 | 0.996 | 0.748 | 2.191 |
| CoMDS | 0.771 | 0.891 | 0.880 | 0.538 | 0.698 | 0.528 | 0.994 | 0.996 | 0.749 | 8.157 |
| tuned LoCoMDS | 0.755 | 0.841 | 0.824 | 0.555 | 0.699 | 0.578 | 0.990 | 0.996 | 0.769 | 3.857 |
| fixed LoCoMDS | 0.753 | 0.830 | 0.811 | 0.558 | 0.695 | 0.586 | 0.990 | 0.996 | 0.764 | 4.742 |

The lowest-loss embedding, the highest-ambient-trust embedding, and the oracle are the same point: weight 0, seed 1. The oracle label was applied after evaluation. That embedding was already inside the Rashomon subset because it holds `L_min`. Trust and the oracle were not used to set ε or the LoCoMDS cell.

Height triplet accuracy sits between 0.538 and 0.610 for every row. Arc triplet accuracy for the best individual is 0.890 and for CoMDS is 0.880. The gap between isometric and balanced scores is the height axis. Every method orders the spiral's arc more successfully than it recovers the sheet.

The gallery is `comparison_gallery.png`, with the same color scale and equal aspect. The best individual is an open curve. CoMDS is a smoother hook. Tuned and fixed LoCoMDS resemble each other. The matched-pool refit at seed 0 is crumpled. Weights 5 and 10 in the candidate gallery are two blobs.

Procrustes RMSE between selected embeddings: tuned LoCoMDS against the fixed cell is 0.039. CoMDS against the best individual is 0.126. The ambient refit at seed 1 against the best individual is 0.017, and that refit's balanced triplet accuracy is 0.787. The matched-pool refit at seed 0 against the best individual is 0.636.

The cutoff graph and the matched-pool graph each keep 10 edges per point. Their Jaccard overlap is 0.751.

## Answers

1. The average terminal loss stays near the minimum through alignment weight 0.1 and rises at 0.5, 5, and 10, while the alignment penalty falls from 1.47 to 0.004. Seeds at weight 0 already span 0.160, more than the 5% band of 0.106. The low-loss region is real in the averages. It does not contain every small-weight training run, and it is not the USPS plateau copied onto this dataset.

2. The six primary members are geometrically distinct. Their mean Procrustes RMSE is 0.291 and their mean neighborhood overlap is 0.729. The gallery shows one open curve and five hooks. Disagreement between seeds at a fixed weight (Procrustes 0.216) is a large share of the pool's diversity. Weights 5 and 10 pull every seed into a similar two-blob layout.

3. Tuned LoCoMDS and the historical cell differ by 0.002 in balanced triplet accuracy and by 0.039 in Procrustes RMSE. The selector's margin over the second cell is 0.001 in adjusted LCMC, and 27 cells sit within 0.005 of the winner. On this pool the historical cell is close to the tuned embedding. The selected cell is the most global tau in the grid.

4. CoMDS balanced triplet accuracy is 0.771. The mean of the six members is 0.756. The mean of the three unaligned embeddings is 0.748. The best individual is 0.789. CoMDS is above the member average and below the best member. Its max adjusted LCMC, 0.749, is also below that member's 0.779.

5. Tuned LoCoMDS balanced triplet accuracy is 0.755, level with the member mean of 0.756 and below the best member. Its max adjusted LCMC is 0.769, still below the best member.

6. The matched-pool refit mean is 0.697. The released-cutoff refit mean is 0.717. The ambient-graph refit mean is 0.746. Both scored-graph refits are below CoMDS, below tuned LoCoMDS, below the member mean, and below the unaligned mean. Their native loss on the reference pairs is also higher (2.288 and 2.303 against a member mean of 2.156). The best cutoff-refit seed reaches 0.731, still below the member mean. Replacing the original neighbor graph with the scored graph is the step that lowers intrinsic accuracy on this draw.

7. Checkpoint 17B recovered the An–Tang Swiss-roll picture from 16 classical embeddings: CoMDS stayed rolled, and the adjusted-LCMC walk selected a small-tau cell that unfolded into a sheet. This pilot's inputs are six PaCMAP embeddings. The same walk selects tau 10 and percentile 0.4, and neither consensus is a rectangle. Adjusted LCMC is computed on the rolled ambient coordinates. The result matches the mechanism that local consensus can emphasize structure present in the inputs. It does not reproduce the published sheet, because this input pool does not contain that sheet.

8. The 81-cell LoCoMDS grid is the bottleneck, at 1177 seconds with two workers. The nine refits took 853 seconds because they shared the machine with that grid; an uncontended PaCMAP fit of this size took 5 to 12 seconds. CoMDS took 37 seconds. Candidate generation took 184 seconds. Evaluation took about 16 seconds. Thirteen local cells reached the iteration cap. Peak resident memory during the grid was about 0.7 GB for the Python refit and about 0.6 GB for each R worker.

## Runtime

| stage | seconds |
| --- | --- |
| 24 candidate fits | 183.5 |
| CoMDS | 36.6 |
| LoCoMDS 81-cell grid | 1176.8 |
| fixed LoCoMDS cell | 10.8 |
| nine Sun refits, sharing the machine with the grid | 853.2 |
| evaluation and figures | 16 |

## Failures and limitations

The upstream checkouts were not modified. Pandas 2.2.3 still returns the grouping column from `groupby.apply`; it emitted a deprecation warning and the source index was present. The loader-worker warning is recorded above. The 13 LoCoMDS warnings were counted and not saved. Consensus native loss is on a different coordinate scale and is not a PaCMAP comparison. The common pair set is seed 0's saved pairs, the same evaluation choice as Checkpoint 17A. The large neighbor graph is seed 2's for every refit, matching the released overwrite. `num_workers = 12` matches the script on a 4-core machine. R is 4.3.3; the manuscript lockfile asked for 4.4.0. The coMDS package is `0.0.0.9000` at `0570fe2`.

One data seed, one sample size, and one method family. Height is weakly recovered by every embedding, including the oracle. Ambient trust stays above 0.90 even for the two-blob embeddings at weight 10, so trustworthiness alone does not identify the open curve. The finite pool is not the continuous Rashomon set.

## Proposed replication

The pilot ran, so a follow-up can be specified. It is not started.

Three datasets, five data seeds each: `431, 432, 433, 434, 435`. The Checkpoint 17C seed 331 is not reused.

- Swiss roll: the same `swiss_roll_dgp` call as this pilot, `n = 400`, `t_max = 3.4 * pi`, noise 0.1, then `scale()`.
- S-curve: an R generator locked here, before any S-curve embedding is fit. With `set.seed(data_seed)` and `n = 400`, draw `t` uniform on `(-1.5 * pi, 1.5 * pi)` and height uniform on `(0, 2)`, set `x = sin(t)`, `y = height`, `z = sign(t) * (cos(t) - 1)`, add Gaussian noise of standard deviation 0.1, then `scale()`. Latent coordinates are `(t, height)`. The coMDS manuscript has no S-curve generator; this formula is the one the follow-up will use.
- Gaussian mixture: `mixture_of_gaussians_dgp()` after `set.seed(data_seed)`. The function fixes the sample size at 600. It is not edited.

The candidate grid, training seeds, common-pair convention, primary ε = 0.05, cutoff 0.01, 81-cell LoCoMDS grid, two workers, and refit seeds stay as in this pilot. ε is not revised per dataset. If a dataset returns a singleton or the full pool at ε = 0.05, that fact is reported and the tolerance stays.

Triplet draws for the two manifolds use NumPy generator `data_seed`, 4000 triplets, frozen before scoring. The manifold primary metric remains balanced intrinsic triplet accuracy. The Gaussian primary metric is 10-nearest-neighbor accuracy against the generating cluster labels. That score is evaluation only. It is not used to choose ε or a LoCoMDS cell.

Every replication reports four differences: CoMDS minus the mean of the primary members, CoMDS minus the lowest-native member, tuned LoCoMDS minus the fixed cell, and each consensus method minus the matched-pool refit mean. A finished archived run is a successful measurement. The pilot's pattern is something to look for, not a gate: loss rising by weight 5, ε = 0.05 strictly between one member and the full pool, tuned and fixed LoCoMDS within 0.02 balanced triplet accuracy, and either consensus method above the lowest-native member. Checkpoint 17D's other aggregators stay out.

At this pilot's cost, five seeds and three datasets are on the order of six hours if the LoCoMDS grid remains near 20 minutes and the refits are not run on top of it.
