# Checkpoint 17C — candidate pool

The protocol in `research/checkpoint17c/protocol.json` was committed in `de3f231` before any candidate was scored. This file records the pool that protocol produced. Intrinsic triplet accuracy is in `CHECKPOINT_17C_PILOT.md`.

## Data

The draw uses `swiss_roll_dgp` from the coMDS manuscript (`0570fe2`), `set.seed(331)`, `n = 400`, `t_max = 3.4 * pi`, noise standard deviation 0.1, then `scale()`. A replay of the same RNG stream matches the function's `X` and `t` and also keeps the height drawn before the noise. This is a new draw. `runif(n)` depends on `n`, so these 400 rows are not a slice of the Checkpoint 17B `n = 1000` archive.

Latent coordinates are `(t, height)`. The methods see the scaled noisy coordinates.

## Training

Parametric PaCMAP follows `experiment_1.py`: PCA alignment target, 450 epochs, ANN layers `[100, 100, 100]`, ReLU, loss coefficients `[1, 1, 1]`, `num_workers = 12`. RashomonDR at `0ab277d` was imported and not edited. There are no class labels. The unused `n_classes` field is 1. `missing_ratio = 0.9` is recorded because the script draws that mask; PCA alignment does not use it, and the trainer reseeds NumPy from the training seed after the draw.

Alignment weights: `0, 0.01, 0.05, 0.1, 0.5, 1, 5, 10`. Training seeds: `0, 1, 2`. That is 24 candidates. Pair files come from nonparametric `pacmap.PaCMAP(random_state=seed)`, one file per seed, shared across weights. The grid includes zero, several small weights, intermediate weights, and weights large enough to pull the embedding toward PCA. The USPS terminal-loss curve from Checkpoint 17A was used only to decide which strengths to include.

Each uncontended fit took 5.4 to 11.6 seconds. The 24 fits sum to 183.5 seconds. PyTorch warned that 12 loader workers exceed the 4 cores on this machine. The fits finished.

## Native loss

Every embedding is scored with the terminal PaCMAP objective on the seed-0 neighbor, mid-near, and further pairs: neighbor weight 1, further weight 1, mid-near weight 0. The alignment penalty is the mean squared gap from cosine 1 and is not added into this loss.

The minimum is 2.117 at weight 0, seed 1. The maximum is 2.557 at weight 10, seed 2.

Mean terminal loss by alignment weight:

| weight | mean native | min | max | mean alignment penalty on further pairs |
| --- | --- | --- | --- | --- |
| 0 | 2.194 | 2.117 | 2.278 | 1.472 |
| 0.01 | 2.260 | 2.157 | 2.315 | 0.425 |
| 0.05 | 2.264 | 2.153 | 2.331 | 0.166 |
| 0.1 | 2.218 | 2.156 | 2.333 | 0.212 |
| 0.5 | 2.326 | 2.316 | 2.337 | 0.040 |
| 1 | 2.322 | 2.294 | 2.346 | 0.031 |
| 5 | 2.479 | 2.469 | 2.485 | 0.009 |
| 10 | 2.545 | 2.536 | 2.557 | 0.004 |

The average loss stays within 5% of the minimum through weight 0.1 (the weight-0.1 mean is 2.218, a relative gap of 0.048). It rises at 0.5 (relative gap 0.099) and is higher again at 5 and 10. The alignment penalty falls across the same grid, from 1.47 to 0.004. Individual seeds at weight 0 already span 0.160, which is wider than the 5% band of 0.106. A low-loss region is visible in the averages and in the collapse of the alignment penalty. It does not contain every small-weight run.

`native_loss_plateau.png` shows the 24 points.

## Three membership rules

These rules are not interchangeable.

1. Sun's released cutoff keeps filename weight `<= 0.01`. That is 6 embeddings: both of weights 0 and 0.01, all three seeds.
2. Definition 3.1 is `L <= L_min + δ`. The manuscript does not give δ a number. Diagnostic additive counts, which were not used to choose the aggregated set, are 1, 1, 5, 6, and 24 at δ = 0, 0.01, 0.05, 0.1, and 0.5.
3. The REDR rule is `L <= L_min + ε * max(|L_min|, 1e-8)` with `L_min` the minimum in this fixed pool. The prespecified primary tolerance is ε = 0.05. The threshold is 2.223. Six embeddings are inside it:

| weight | seed | native |
| --- | --- | --- |
| 0 | 1 | 2.117 |
| 0.05 | 2 | 2.153 |
| 0.1 | 2 | 2.156 |
| 0.01 | 1 | 2.157 |
| 0.1 | 1 | 2.165 |
| 0 | 2 | 2.185 |

Multiplicative membership counts, also diagnostic, are 1, 1, 1, 4, 6, 14, 24, and 24 at ε = 0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, and infinity. ε = 0.05 is neither a singleton nor the whole pool, so it was not replaced. ε = 0 is a singleton: the minimum itself. This pool is a finite trained set. It is not an enumeration of the continuous Rashomon set.

The cutoff set and the ε = 0.05 set each have six members and they are not the same six. Three embeddings are in both. The cutoff set includes weight-0 seed 0 and two weight-0.01 runs whose native loss is outside the 5% band. The loss set includes weight 0.05 seed 2 and both weight-0.1 seeds 1 and 2, which the cutoff excludes.

## Diversity

Pairwise Procrustes RMSE, corrected 10-nearest-neighbor Jaccard overlap, and mean absolute disagreement of mean-scaled distances:

Mean Procrustes RMSE is 0.216 for pairs that share a weight and differ in seed, and 0.299 for pairs that share a seed and differ in weight. Inside the six primary members the mean Procrustes RMSE is 0.291 and the mean corrected 10-nearest-neighbor overlap is 0.729. Across all 24 candidates that overlap is 0.586.

Mean distance disagreement over all pairs is 0.206. Seed-to-seed disagreement at a fixed weight is large. The gallery shows why: at weight 0 the three seeds are an open curve, a hook, and a question-mark shape. At weights 5 and 10 every seed collapses toward two color-separated blobs, which is the PCA alignment compromising the embedding. The primary subset mixes the open curve at weight 0 seed 1 with five hook-shaped embeddings. Those six are not copies of one layout.

The candidate gallery is `research/checkpoint17c/candidate_gallery.png`. Point color is latent `t` in every panel, and each panel has equal aspect.
