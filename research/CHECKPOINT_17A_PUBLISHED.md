# Checkpoint 17A — Published results

The published experiment was not reproduced. A reduced run of the original scripts is an implementation check. It is not Table 1 and it is not Figure 5.

## The result that would count

Table 1 reports triplet-PCA before and after PCA alignment. The USPS row for parametric PaCMAP is 0.82 before and 0.87 after (difference 0.05). The paper does not say which label weight is "after," whether the cell is a mean over the five seeds, or which seed. Figure 3, which is MNIST rather than USPS, shows the aligned picture at `λ_PCA = 0.1`. Figure 5 shows a USPS parametric PaCMAP embedding, the common-knowledge embedding, and a five-method bar chart. The arXiv HTML does not print the bar values.

A match would need the authors' arrays, the 47-weight by 5-seed pool, the loss-plateau cutoff they describe in Appendix E, and the same aggregation. The repository does not contain the arrays. Appendix E's machine is an A5000 with 128 GB. This machine has 4 CPU cores, no GPU, and 15 GB of RAM.

One real USPS PaCMAP fit, 9,298 points, 450 epochs, weight 0, seed 0, took about three and a half minutes. The paper's grid is 47 weights × 5 seeds × 5 methods × 2 tasks, and that product is only one dataset. USPS is one of the smaller image sets. MNIST and Fashion-MNIST are 70,000 points. Scaling the measured USPS fit by the weight and seed factors alone, without the other methods or the other datasets, is on the order of 47/1 × 5/1 × 3.5 minutes, about 14 hours for USPS PaCMAP PCA only, before concept alignment, the other four methods, and the larger datasets. The authors describe the embedding stage as parallel across a GPU. It was not run here. That is why the published grid is infeasible on this machine, not because the script refuses to start.

## What the smoke stand-in can and cannot say

The smoke pool is four Gaussian blobs written into the USPS loader path. Triplet PCA there is a 15-comparison score on four class medians. kNN accuracy is 1.0 for every candidate and every refined embedding. The refined triplet-PCA numbers are lower than the weight-0 numbers. None of that is a discrepancy with Table 1, because the input is not the paper's dataset and the grid is not the paper's grid.

The smoke run does establish three facts about the released code:

1. `experiment_1.py` trains and saves an embedding without ever forming a loss Rashomon set.
2. `experiment_2.py` admits embeddings by filename weight. On this pool the admitted embeddings have worse recorded pair sums than embeddings the cutoff drops.
3. The refinement path runs, once pandas is old enough to keep the grouping column, and it writes a new embedding from the selected edges.

## OpenML USPS, reduced protocol

The digits are OpenML `usps` version 2: 9,298 × 256, labels stored as 1 through 10 in digit order. The loader does not remap them. The protocol that was actually started is parametric PaCMAP, task `pca`, missing ratio 0.9, weights `{0, 0.001, 0.01, 0.1}`, seeds 0 and 1, 450 epochs, `num_workers=12`, then the authors' loss and triplet-PCA scripts, then `experiment_2.py` at cutoff 0.01 and the authors' refined-metric script.

Deviations from the paper, stated before the numbers:

- 4 weights, not 47. Two seeds, not five.
- One method and one task, not five methods and both tasks.
- Membership is the code's label-weight cutoff, not a loss plateau. Weight 0.1 is outside that cutoff, so a before/after comparison at 0 versus 0.1 is not a comparison inside the set the code builds.
- CPU torch 2.15 and pandas 2.2.3, not the authors' GPU and not the unpinned pandas that crashes the refit.
- OpenML's label coding is 1–10. If the authors' file used 0–9, class medians are the same partition up to a name shift, because each code still denotes one digit.

The grid ran from 2:37 PM to 3:08 PM Pacific. Weights 1 and 10, seed 0 only, were added from 3:12 PM to 3:17 PM Pacific after the first slice did not contain a triplet-PCA value near 0.87. Those two fits are still the authors' script. They are not the rest of the 47-weight list.

Triplet PCA below is `experiment_1_metrics.py`'s number: `faster_centroid_triplet_eval` on `PCA()` with every component, class medians, no per-axis standardization. The same function on a two-component PCA, and a mean-centroid variant of Appendix C.2, were computed afterwards as a discrepancy check. Neither variant produces 0.82 and 0.87.

| Weight | Seed | Triplet PCA | Neighbor term | Recorded sum | Cutoff 0.01 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0 | 0.852 | 0.184 | 0.880 | yes |
| 0 | 1 | 0.841 | 0.182 | 0.906 | yes |
| 0.001 | 0 | 0.858 | 0.183 | 0.883 | yes |
| 0.001 | 1 | 0.858 | 0.186 | 0.906 | yes |
| 0.01 | 0 | 0.856 | 0.182 | 0.899 | yes |
| 0.01 | 1 | 0.851 | 0.183 | 0.879 | yes |
| 0.1 | 0 | 0.827 | 0.182 | 0.881 | no |
| 0.1 | 1 | 0.836 | 0.183 | 0.900 | no |
| 1 | 0 | 0.858 | 0.189 | 0.826 | no |
| 10 | 0 | 0.840 | 0.266 | 0.571 | no |

| Quantity | Published | This run | Difference |
| --- | ---: | ---: | ---: |
| USPS PaCMAP triplet PCA, before | 0.82 | 0.852 and 0.841 at weight 0 | +0.032 and +0.021 |
| USPS PaCMAP triplet PCA, after | 0.87 | 0.827 and 0.836 at weight 0.1; 0.858 at weight 1; 0.840 at weight 10 | the published cell rises by 0.05; weight 0.1 falls by about 0.02 |
| Figure 5 bar chart | not printed as numbers | not claimed |  |

The refined embeddings, scored by `experiment_2_metrics.py` after that script standardizes each axis, have triplet PCA 0.840 (seed 0) and 0.779 (seed 1). The same embeddings without that standardization score 0.790 and 0.770. kNN accuracy at 15 neighbors is 0.964 and 0.966 at weight 0, and 0.968 and 0.969 after refinement. That is a gain of about 0.003. Figure 5's caption says the refined embedding improves the metrics. The kNN movement is in that direction and is small. The triplet-PCA movement is down, and the candidate script does not standardize while the refined script does, so the two official numbers are not on the same scaling.

The neighbor term of the post-hoc recorder stays near 0.183 from weight 0 through weight 1 and rises to 0.266 at weight 10. The default cutoff 0.01 drops weights 0.1 and 1, where that neighbor term has not risen. The cutoff is not the plateau of this recorder.

Two-component PCA and class means move the weight-0 scores by about 0.01. They do not land on 0.82 or 0.87. OpenML features lie in `[-1, 1]`. Labels are 1 through 10, a bijection with the ten digits, so the class partition is the digit partition. What remains unresolved is the authors' exact array, the unpublished choice of which weight is "after," and the three seeds that were not trained. The two seeds that were trained agree to about 0.01. A third seed is unlikely to create a 0.05 rise that neither of these seeds shows at weights 0, 0.1, 1, or 10.

Randomness is two seeds at the small weights and one seed at weights 1 and 10. One USPS PaCMAP fit took about 3.5 minutes when the neighbor pairs were not cached and about 2.2 minutes when they were. The eight-embedding grid plus refinement took 31 minutes. Procrustes disparity from weight 0 to weight 0.1, seed 0, is 0.033. From weight 0 to weight 10 it is 0.222. Seed-to-seed disparity at weight 0 is 0.065. Inside the cutoff, a second seed moves the embedding as much as the alignment weight does. The large weight, which the cutoff excludes, is the one that moves it further.
