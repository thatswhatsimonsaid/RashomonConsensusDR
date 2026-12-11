# Checkpoint 17D — proposed replications

This study is not started. The archived Swiss roll, seed 331, stays outside it. Nothing in the proposal drops a method because it lost on that roll.

## Designs

Five new realizations of each generator. The data seeds are 44001, 44002, 44003, 44004, and 44005. The same five integers are used for every generator. The streams differ because the generators differ. Seed 331 is not reused.

Swiss roll. The Checkpoint 17C generator: `n = 400`, `t` uniform on `(pi, 3.4 * pi)`, height uniform on `(-1, 1)`, `x = t * cos(t)`, `y = t * sin(t)`, `z = height`, Gaussian noise of standard deviation 0.1, then `scale()`. Latent coordinates are `(t, height)`. The metrics stay the Checkpoint 17C triplet suite, with a new frozen triplet set per realization. Balanced triplet accuracy remains primary. Arc and height are reported separately. Isometric triplet accuracy remains the arc-length score.

S-curve. The formula locked in Checkpoint 17C, before any S-curve fit. With `n = 400`, draw `t` uniform on `(-1.5 * pi, 1.5 * pi)` and height uniform on `(0, 2)`, set `x = sin(t)`, `y = height`, `z = sign(t) * (cos(t) - 1)`, add Gaussian noise of standard deviation 0.1, then `scale()`. Latent coordinates are `(t, height)`. The same triplet metrics as the Swiss roll. The coMDS manuscript has no S-curve generator.

Gaussian mixture. `mixture_of_gaussians_dgp()` from the manuscript, called after `set.seed(data_seed)`. The function draws three clusters of sizes 150, 200, and 250 in three dimensions, then scales the sample. It returns labels 1, 2, and 3. There is no arc coordinate and no height coordinate. The metrics are:

- Ambient trustworthiness and continuity at 10 neighbors, the same global scores as this checkpoint.
- Neighborhood purity: for each point, the fraction of its 10 nearest embedding neighbors that share its generating label, then the mean of those fractions.
- A frozen set of within-cluster and between-cluster pairs, drawn once per realization, scored by whether the embedding ranks the within-cluster pair closer. That is a cluster-separation score. It is not a triplet on an invented curve.

Digits, optional and not part of the first 15 realizations. scikit-learn digits: 1,797 images, 64 pixels, digits 0 through 9. Two evaluations have to stay separate. A label score on the points that were embedded is transductive. It says how the embedding arranges the sample it saw. Out-of-sample generalization needs a map from a new image to the embedding. Sun's parametric PaCMAP refit has that map. CoMDS, LoCoMDS, Procrustes, distance MDS, spectral embedding, Meta-Spec, Multi-SNE, and concatenation PCA, as run here, read candidate coordinates and do not define a map for a new image. A transductive kNN accuracy is not an out-of-sample result. A digits grid is also a different cost: this checkpoint timed n = 400, and digits has about 4.5 times as many points. One cell should be timed before any digits grid. That timing is not part of this proposal's hour estimate.

## What is held fixed

The candidate grid stays the Checkpoint 17C grid: PaCMAP, PCA alignment, weights `{0, 0.01, 0.05, 0.1, 0.5, 1, 5, 10}`, seeds `{0, 1, 2}`, 450 epochs, loss coefficients `[1, 1, 1]`, terminal native loss with neighbor weight 1, further-pair weight 1, and mid-near weight 0. The primary subset is multiplicative epsilon 0.05. Epsilon is not revised when a realization returns one member or the full pool. That count is reported.

The aggregators stay the full Checkpoint 17D set: Sun's graph refit, CoMDS, LoCoMDS retuned on each subset, the historical LoCoMDS cell, the held-fixed cell from a previous subset only as a labeled sensitivity and not as the unrestricted baseline, generalized Procrustes, one-shot Procrustes, averaged-distance MDS, mean-affinity spectral embedding, Meta-Spec kPCA, Meta-Spec UMAP, Multi-SNE, and concatenation PCA. Uniform source weights stay in force unless the method defines its own weights. Meta-Spec's ensemble weights are the manuscript's weights.

Random subsets stay cardinality-matched to the loss subset. If epsilon 0.05 returns k members, the random subsets have k members, not always six. Ten draws for the inexpensive methods. Three shared draws for tuned LoCoMDS. The 60-second rule from this checkpoint is not reopened inside a realization.

The strong baselines stay: mean of the loss-subset members, mean of all candidates, lowest native loss, highest trustworthiness, the oracle labeled as diagnostic, and the ambient-graph refit. The oracle does not choose a setting.

## Contrasts

For each aggregator and each realization, the same six differences as this checkpoint, on that realization's primary metric. For the Swiss roll and the S-curve the primary metric is balanced intrinsic triplet accuracy. For the Gaussian mixture the primary metric is neighborhood purity, with trustworthiness reported beside it. The 4,000 triplets inside one realization are not independent replications. The five realizations are the replications. Their spread is the uncertainty statement. A test that treats triplets as samples is not part of the study.

The loss-subset result on seed 331 is not one of the five Swiss-roll realizations. It can be plotted next to them and named as the pilot.

## Cost and storage

On this 4-core machine with two R workers, one n = 400 realization of the design above is dominated by six 81-cell LoCoMDS grids. This checkpoint measured those grids at 1,177 to 2,117 seconds each, 9,970 seconds together, including the reused loss-subset grid. The rest of one realization was about 40 minutes: candidates about 3 minutes, CoMDS about 5 minutes, the two fixed LoCoMDS cells about 14 minutes, Multi-SNE about 11 minutes, Meta-Spec under 1 minute, uncontended Sun refits about 6 minutes, and evaluation about 1 minute. A planning figure is about 3.5 hours per realization. Fifteen realizations are on the order of 50 hours. Grids in which many cells hit 300 iterations were the slow ones. A realization can land outside that range.

This checkpoint's directory is 6 MB, including every embedding, record, and figure. Fifteen realizations of the same outputs are on the order of 100 MB. Storage is not the constraint.

The screening already in force is the three-draw limit on tuned LoCoMDS. It stays, and it is disclosed. No other method is removed because of the seed-331 scores. Sun's refit lost on the loss subset and won on the full pool. Meta-Spec UMAP was nearly flat under loss restriction and won on the weight cutoff. Both stay. Spectral embedding and Meta-Spec kPCA scored lowest on the loss subset. They stay.

## What would change the design

A realization whose epsilon-0.05 subset has one member, or all 24, is reported with that count. The tolerance is not edited. If a method hits the iteration cap on the selected cell, the cap is recorded and the embedding is kept. A cheaper substitute is not written down under the original method's name. Digits, if it is added later, starts with one timed cell and an explicit split between transductive scores and out-of-sample scores.
