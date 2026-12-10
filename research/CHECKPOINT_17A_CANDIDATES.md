# Checkpoint 17A — Candidate generation

The generator that was executed is unmodified `experiment_1.py` from RashomonDR `0ab277d`. It was not replaced by a random-restart pool, and REDR `common_knowledge.py` was not called.

## What the script does, and what it does not

Each process trains one method, one task, and one label weight, for seeds `0 .. n_repeats-1`. Parametric PaCMAP uses 450 epochs, the three-layer width-100 ReLU network, loss coefficients `[1, 1, 1]`, and neighbor pairs taken from a nonparametric `pacmap.PaCMAP(random_state=seed)` fit. Parametric UMAP is `cne.CNE(parametric=True, loss_mode="umap")` at the library defaults (200 epochs, `k=15`). The script writes the embedding and a scatter plot. It does not write a loss and it does not apply Definition 3.1 or Definition 3.2.

The paper's pool is 5 seeds times the 47 weights listed in `experiment_1_metrics.py`, for each method and each task. That list is not inside `experiment_1.py`. A caller has to loop.

## Smoke stand-in

Published USPS is 9,298 × 256. A first end-to-end pass used a synthetic stand-in so a crash in the original script could be separated from the cost of the real digits. The array is four Gaussian blobs, `n = 400`, `d = 32`, classes `{0, 1, 2, 3}`, NumPy seed 17. It was written to the filenames `data_prep("USPS")` reads. It is not USPS, and no number below is a Table 1 or Figure 5 number.

Settings that match the authors' script, not REDR defaults:

| Choice | Value |
| --- | --- |
| Method | `pacmap`, plus one `umap` fit |
| Tasks | `pca` and `concept` |
| Missing ratio | 0.9 |
| Seeds | 0 and 1 (`--n_repeats 2`) |
| Label weights | 0, 0.001, 0.01, 0.1, 1, 10 |
| PaCMAP epochs | 450, as written in the script |
| `num_workers` | 12, as written in the script |

That is 24 PaCMAP embeddings and 1 UMAP embedding. The PaCMAP grid finished between 2:24 PM and 2:29 PM Pacific on 10 December 2026. The UMAP fit logged annoy kNN construction and finished epochs 0, 40, 80, 120, and 160 of 200 in 13 seconds. The authors' UMAP path runs on this CPU without pykeops.

### Recorded pair scores

`experiment_1_metrics.py --metric_type Loss` loaded the 12 files that exist for each task and skipped the other 35 weights in its 47-value list. `record_loss_pacmap` returns a per-point neighbor term, mid-near term, and further-point term. The table uses the mean of each term. These are the script's post-hoc scores. They are not the scalar the trainer optimized, and the script never thresholds them.

On the PCA task the lowest recorded sum is at weight 10 (0.744, seed 0), not at weight 0 (0.774 and 0.784). On the concept task the lowest sum is also at weight 10 (0.349, seed 1). The weights the default cutoff keeps, `λ ≤ 0.01`, are the higher sums. A loss plateau was not computed by the code, and on this stand-in the cutoff keeps the worse recorded scores and drops the better ones.

| Task | Weight | Seed 0 sum | Seed 1 sum | Seed 0 triplet PCA | Seed 1 triplet PCA | Kept by cutoff 0.01 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| pca | 0 | 0.774 | 0.784 | 0.800 | 0.600 | yes |
| pca | 0.001 | 0.779 | 0.787 | 0.867 | 0.600 | yes |
| pca | 0.01 | 0.782 | 0.784 | 0.600 | 0.467 | yes |
| pca | 0.1 | 0.751 | 0.771 | 0.533 | 0.800 | no |
| pca | 1 | 0.775 | 0.773 | 0.867 | 0.867 | no |
| pca | 10 | 0.744 | 0.748 | 0.867 | 0.867 | no |
| concept | 0 | 0.772 | 0.786 | 0.800 | 0.600 | yes |
| concept | 10 | 0.374 | 0.349 | 0.733 | 0.733 | no |

Triplet PCA is the authors' `faster_centroid_triplet_eval` on a full `PCA().fit_transform`, which uses class medians. The labeled values match `score_list_TripletPCA.npy` written by `experiment_1_metrics.py`. With four classes the score has 15 comparisons, so it moves in steps of 1/15. kNN accuracy from `faster_knn_eval_series` is 1.0 at every k in `{1, 3, 5, 10, 15, 20, 25, 30}` for every embedding. The blobs are linearly separable. That metric cannot show a refinement gain here.

### Diversity

Procrustes disparity (`scipy.spatial.procrustes`) between embeddings:

- PCA, same weight, two seeds: median 0.167.
- PCA, different weights, same seed: median 0.348. The largest is 0.729 (weights 0.01 and 0.1, seed 1). The smallest is 0.0008 (weights 0 and 0.001, seed 0).
- Concept, same weight, two seeds: median 0.668. Two seeds of one objective are already far apart.
- Concept, different weights, same seed: median 0.439.

The generator is an alignment-weight sweep plus seeds. It is not a pool of restarts at one fixed objective. On this stand-in the sweep does not produce a uniform increase in geometric distance as the weight grows. Some large weights land on nearly the same embedding as weight 0, and some neighboring weights do not. Seed-to-seed disparity at a fixed weight can exceed weight-to-weight disparity. The embeddings that do move are geometrically different from a duplicate restart. The embeddings that do not move are not a diverse Rashomon set just because their filenames differ.

### Membership

No file carries a Rashomon flag. Applying Definition 3.1 would require choosing `L_DR` and `δ`. The released membership rule used later by `experiment_2.py` is the filename weight. Under the default cutoff, 6 of 12 PCA embeddings and 6 of 12 concept embeddings are members, and they are not the six with the lowest recorded sums.

## OpenML USPS

The digit arrays are OpenML `usps` version 2, 9,298 × 256, labels 1 through 10. One unmodified PaCMAP PCA fit at weight 0 and seed 0 took from 2:33 PM to 2:37 PM Pacific. The reduced grid is weights `{0, 0.001, 0.01, 0.1}` with seeds 0 and 1, then weights 1 and 10 with seed 0, task `pca`, 450 epochs. The triplet-PCA table is in the published-results report.

Procrustes disparity at a fixed weight, two seeds, has median 0.051 (maximum 0.094 at weight 0.01). Disparity from weight 0 to weight 0.1, seed 0, is 0.033. From weight 0 to weight 10, seed 0, is 0.222. On the real digits, the embeddings the default cutoff keeps are about as far apart across seeds as they are across the small weights. The weight that moves the embedding further, 10, is outside the cutoff, and its post-hoc neighbor term rises from about 0.184 to 0.266. The generator is still the alignment sweep. In the region the released cutoff retains, this sweep does not produce a pool that is geometrically much wider than two seeds of one objective.

## What was saved

Every smoke embedding, the nonparametric pair arrays, the 50-NN graphs, the refined embeddings, the authors' score arrays, and the labeled score table are under `research/checkpoint17a/archive/smoke/`. The UMAP embedding is included. Torch checkpoints were produced by the script and were not committed. The commands that regenerate them are in `research/checkpoint17a/COMMANDS.md`.
