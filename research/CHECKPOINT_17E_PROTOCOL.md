# Checkpoint 17E protocol

Locked before any new intrinsic score. The parent is Checkpoint 17D, commit `6a43dab`. Seed 331 stays the pilot and is not one of the independent realizations.

## What is being asked

Five questions, on more than one dataset. Rashomon restriction may or may not help. An aggregator may or may not beat the lowest-native-loss individual. Sun's refit may or may not get worse under restriction. Negative answers stay in the report.

The independent unit is the dataset realization. Triplets, points, candidates, and random subsets are not replications. Three realizations per dataset are too few for a significance test. The report gives each realization, the mean, the spread, and the win count.

## Data

Independent seeds: 44001, 44002, 44003. Seeds 44004 and 44005 stay in the earlier proposal and are not run.

Swiss roll. Checkpoint 17C generator with `set.seed(data_seed)`: `n = 400`, `t` uniform on `(pi, 3.4 * pi)`, height uniform on `(-1, 1)`, noise standard deviation 0.1, then `scale()`. Latent columns are `(t, height)`. Arc length is the integral of `sqrt(1 + t^2)` from `pi` to `t`. Parameter triplets and arc-length triplets are both reported. Balanced triplet accuracy rescales `t` and height. It is not an arc-length score.

S-curve. The formula locked in Checkpoint 17C: `t` uniform on `(-1.5 * pi, 1.5 * pi)`, height uniform on `(0, 2)`, `x = sin(t)`, `y = height`, `z = sign(t) * (cos(t) - 1)`, noise 0.1, then `scale()`. The curve speed is 1, so arc length differs from `t` by a shift. Both scores are still computed.

Gaussian mixture. `mixture_of_gaussians_dgp()` after `set.seed(data_seed)`. Labels 1, 2, and 3. There is no arc and no height.

Frozen triplets: 4,000, `redr.metrics._sample_triplets`, NumPy generator `data_seed`. Written when the data are written. The epsilon sweep uses the archived Checkpoint 17C triplet file, not a new draw.

## Candidates

PaCMAP, PCA alignment, weights `{0, 0.01, 0.05, 0.1, 0.5, 1, 5, 10}`, seeds `{0, 1, 2}`, 450 epochs, loss coefficients `[1, 1, 1]`, ANN `[100, 100, 100]`, ReLU. `num_workers = 2`. One pool per realization, reused for every condition.

Primary native loss is the Checkpoint 17C terminal objective on seed 0's nonparametric PaCMAP pairs: neighbor weight 1, further-pair weight 1, mid-near weight 0. Reference-loss uncertainty is the range of that embedding's loss across the three seed pair sets. Membership uses the seed-0 value only.

Epsilon 0.05 is the primary tolerance: `L <= L_min + 0.05 * max(|L_min|, 1e-8)`. The weight cutoff is `weight <= 0.01`. Random subsets have the same count as the epsilon-0.05 set. Ten draws, NumPy generator `data_seed`, sampled without replacement and sorted into candidate order. The same draws are used for every method.

If epsilon 0.05 returns one member or all 24, that count is reported and the tolerance is not changed.

## Epsilon sweep

On the archived 24 PaCMAP embeddings only. Tolerances `0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, infinity`. Membership comes from the archived native losses. Identical member lists share one fit.

A singleton is returned unchanged by every embedding-only aggregator, with `method_applied = identity`. Sun's graph refinement is not run on a singleton. One member does not vote on another member's edges.

Tuned LoCoMDS is not given a new 81-cell grid on this sweep. Fits from Checkpoint 17D are reused when the member list matches. Fixed-cell LoCoMDS, tau 0.1 and percentile 0.5, is run for every distinct list with at least two members. This sweep is exploratory. Epsilon is not chosen by the latent scores.

## Aggregators

All of the Checkpoint 17D set stays: Sun graph refit, CoMDS, fixed-cell LoCoMDS, one-shot Procrustes, generalized Procrustes, averaged-distance MDS, mean-affinity spectral embedding, Meta-Spec kPCA, Meta-Spec UMAP, Multi-SNE, concatenation PCA.

Tuned LoCoMDS, the 81-cell adjusted-LCMC procedure, is run for the unrestricted pool and the epsilon-0.05 pool of seed 44001 on each dataset. Those three realizations were named here, before any of their embeddings existed. It is not run on random subsets. Fixed-cell LoCoMDS is the method that carries the random-subset comparison. The fixed cell is not described as the tuned procedure.

Sun's refit uses the seed-2 50-neighbor PaCMAP graph, three refit seeds, and the mean of the three seeds. `label_weight = 0`. The ambient-graph refit, using seed 2's original 10-neighbor pairs, is a baseline.

CoMDS and LoCoMDS use `itmax = 300` and `eps = 1e-6`. `min_distinct_pts` is `0.01 * n`, passed explicitly. Two R workers. An iteration count of 300 is a cap hit. A cap hit is not recorded as convergence. Meta-Spec and Multi-SNE call `set.seed(data_seed)`. The archived pool and the verification rerun use 331. `num_workers = 2` is the machine limit used for every new PyTorch fit. The network, epoch count, and loss coefficients are unchanged.

## Gaussian metrics

Primary contrast metric: size-weighted mean of within-cluster trustworthiness at 10 neighbors. Each cluster is scored on its own points, ambient distances against embedding distances.

Also reported, and not substituted for that primary score:

- Ambient trustworthiness and continuity at 10 neighbors.
- Within-cluster Spearman correlation of pairwise distances, size-weighted.
- Spearman correlation of the three between-centroid distances, ambient against embedding.
- Neighborhood overlap between ambient space and the embedding at 10 neighbors.
- Neighborhood purity: fraction of 10 embedding neighbors that share the generating label.
- Adjusted Rand index of k-means with three clusters against the generating labels. This is a separation diagnostic. It is not a geometry score.

The six contrasts are computed for within-cluster trustworthiness and, separately, for ambient trustworthiness.

## UMAP and InfoNCE

One Swiss roll, seed 44001, the same `X` as the PaCMAP block. Parametric `cne.CNE` as `experiment_1.py` constructs it: `optimizer="adam"`, `parametric=True`, `loss_mode` `umap` or `infonce`, `task_type="pca"`, `n_epochs=200`, `k=15`, trainer temperature 0.5, other arguments at the released defaults.

The numeric weight grid matches PaCMAP. A weight of 1 under UMAP is not claimed to be the same alignment strength as a weight of 1 under PaCMAP.

UMAP native loss is `record_loss_umap`: mean of the per-point neighbor term plus mean of the per-point further-pair term, on seed-0 PaCMAP pairs. InfoNCE native loss is `record_infonce_loss` at temperature 0.5, the trainer temperature, with the same reduction. Temperature 1.0, the metrics-script default, is stored as a sensitivity and does not choose members. Losses are not compared across objectives. Uncertainty is the range across the three pair sets.

Restricted and unrestricted aggregation use the same core aggregators. Tuned LoCoMDS is not run in this pilot. If the first fit of an objective takes longer than 300 seconds, the remaining fits of that objective are not started. That rule reads the clock only.

## Runner

`orchestrate.py` copies `run_r.R` into `work/frozen` before calling it. A job in progress is not pointed at a file that is still being edited. Outputs are skipped when the embedding file already exists. Iteration counts, cap flags, warnings, seconds, and the driver memory high-water mark are written for every R fit.

## Verification of the two Checkpoint 17D exits

The cutoff tuned-LoCoMDS fit and the Multi-SNE fit on random draw 2 exited with status 1 after writing complete embeddings. The log line was a parse fragment produced while `run_r.R` was being edited. Those two fits are rerun from the frozen copy into `work/verification` and compared with the saved arrays. The Checkpoint 17D scores are not replaced. A difference is reported as a reproducibility result.

## Budget

Stage A is the epsilon sweep. Stage B is three PaCMAP realizations of each generator, with tuned LoCoMDS only on seed 44001. Stage C is the UMAP and InfoNCE pilot. Stages stop with completed artifacts if a later stage does not finish. Unevaluated cells stay unevaluated. They are not filled with zeros.
