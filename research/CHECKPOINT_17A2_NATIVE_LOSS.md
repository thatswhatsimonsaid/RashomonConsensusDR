# Checkpoint 17A.2 — Terminal PaCMAP objective on the archived USPS embeddings

The post-hoc neighbor sum used in Checkpoint 17A is not the training objective. This note evaluates the objective that `PaCMAPLoss` applies at the end of training, on the embeddings already archived, and then on two additional weights that were specified from that curve.

## The objective

`pacmap_weight_schedule` returns neighbor, further, and mid-near weights. For epoch ≥ 200, through the end of the 450-epoch run, those weights are 1, 1, and 0. `loss_coeffs` is `[1, 1, 1]`, so the terminal objective is the neighbor term plus the further term. The mid-near term is computed and multiplied by zero.

With squared distance `r² = ||y_i − y_j||²` and exponent 2:

- Neighbor, constant 10, ten pairs per point: the mean over points of the sum of `(r² + 1) / (r² + 11)`.
- Further, constant 1, twenty pairs per point: the mean over points of the sum of `1 / (r² + 2)`.
- Mid-near, constant 10,000, five pairs per point: the same shape as the neighbor term with denominator `r² + 10001`, then multiplied by 0.

That is `NNLoss`, `FPLoss`, and `MNLoss` in `parampacmap/models/module.py`. It is not `record_loss_pacmap`. The recorder squares `(r² + 1)` a second time before the ratio, and it averages within each point instead of summing. The visualization script then adds the sums of those per-point neighbor and further averages and drops the mid-near term. Checkpoint 17A's recorded sum is that third quantity.

The alignment penalty is Section 4.1, the mean of `(1 − cosine)²` on a pair set. It is reported on its own. It is not added into the native objective. During training it is multiplied by the alignment weight, so at weight 0 its contribution is zero.

## How the embeddings were compared

Every embedding is scored on the seed-0 neighbor, mid-near, and further files (10, 5, and 20 pairs per point). That common reference is what the gaps use. Seed-matched pairs change the native value by at most 0.0026. One frozen random further-pair draw, generator seed 17, twenty targets per point, self allowed, shifts every native value up by about 0.01 and leaves the gaps in the same order. The training loader does not use the saved further pairs: `FastRegressionNSDataloader` redraws them with `torch.randint` every batch. The saved files are the pair arrays `experiment_1.py` wrote. The paper does not say which pair set L_DR uses, so the common seed-0 files are an evaluation choice, stated here, and they are not claimed to be the manuscript's convention.

The minimum on the common pairs is 1.8821, at alignment weight 0, seed 1. The largest absolute gap between two seeds at the same weight is 0.0140, at weight 0. Weights 0.5, 1, 5, and 10 have only seed 0, so those four points have no seed replicate.

## The twelve candidates

Native value is neighbor plus further on the common pairs. The gap is that value minus 1.8821. The relative gap divides by 1.8821. Cutoff membership is weight ≤ 0.01. The seed-band column is gap ≤ 0.0140.

| λ | seed | neighbor | further | mid-near (×0) | native | gap | relative | cutoff | within seed band | alignment penalty |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 1.4165 | 0.4797 | 0.1784 | 1.8962 | 0.0140 | 0.0074 | yes | yes | 1.249 |
| 0 | 1 | 1.4105 | 0.4717 | 0.2416 | 1.8821 | 0 | 0 | yes | yes | 1.311 |
| 0.001 | 0 | 1.4098 | 0.4814 | 0.2015 | 1.8912 | 0.0091 | 0.0048 | yes | yes | 1.195 |
| 0.001 | 1 | 1.4316 | 0.4712 | 0.2442 | 1.9028 | 0.0207 | 0.0110 | yes | no | 1.183 |
| 0.01 | 0 | 1.4118 | 0.4751 | 0.2132 | 1.8869 | 0.0047 | 0.0025 | yes | yes | 0.243 |
| 0.01 | 1 | 1.4069 | 0.4805 | 0.2163 | 1.8873 | 0.0052 | 0.0028 | yes | yes | 0.958 |
| 0.1 | 0 | 1.4093 | 0.4842 | 0.1865 | 1.8935 | 0.0113 | 0.0060 | no | yes | 0.204 |
| 0.1 | 1 | 1.4145 | 0.4773 | 0.1971 | 1.8918 | 0.0096 | 0.0051 | no | yes | 0.210 |
| 0.5 | 0 | 1.4097 | 0.4938 | 0.1592 | 1.9034 | 0.0213 | 0.0113 | no | no | 0.180 |
| 1 | 0 | 1.4202 | 0.5177 | 0.1285 | 1.9379 | 0.0558 | 0.0296 | no | no | 0.153 |
| 5 | 0 | 1.5257 | 0.7230 | 0.0561 | 2.2487 | 0.3666 | 0.195 | no | no | 0.052 |
| 10 | 0 | 1.6267 | 0.9050 | 0.0365 | 2.5318 | 0.6496 | 0.345 | no | no | 0.022 |

Additive membership at other tolerances, still using the same minimum: δ = 0.05 keeps every candidate through weight 0.5 and drops weight 1 and above. δ = 0.1 also keeps weight 1 and drops weights 5 and 10. δ = 0.5 keeps weight 5 and drops weight 10. These tolerances are a grid, not a choice of the manuscript's δ. Appendix E does not give a number.

The alignment penalty falls as the weight rises, which is what the penalty is for. Seed 1 at weight 0.01 is an exception: its penalty is 0.958 while seed 0 at the same weight is 0.243. The penalty is not a stable function of the weight at the cutoff on these two seeds. Because the native objective excludes it, that disagreement does not move the membership gaps.

## Is the weight cutoff a proxy for the plateau?

On these twelve embeddings, weight ≤ 0.01 keeps points whose native gaps are 0 to 0.021. It also drops both seeds at weight 0.1, whose gaps are 0.010 and 0.011, inside the seed band of 0.014. Weight 0.5, one seed, sits just outside that band (gap 0.021). The objective then leaves the band: weight 1 is 0.056 above the minimum, weight 5 is 0.367 above it, and weight 10 is 0.650 above it. Both the neighbor term and the further term rise together at weights 5 and 10.

The released cutoff therefore sits inside the flat region. It is not the boundary between the flat region and the rise. It agrees with a seed-band rule on the weights it keeps, except weight 0.001 seed 1, and it disagrees by excluding weight 0.1. It does separate the clearly elevated weights (1, 5, and 10) from the minimum. That is as far as this grid supports the proxy. The manuscript's "statistically significant increase" is not a test we can apply to twelve points.

Triplet PCA does not track this curve. Weight 5 has triplet PCA 0.853, near the unaligned scores, while its native objective is 19% above the minimum. A run was not kept or dropped because of its triplet score.

![Terminal objective and alignment penalty against alignment weight](checkpoint17a/native/native_objective_vs_weight.png)

The figure is `research/checkpoint17a/native/native_objective_vs_weight.png`. The dashed line is the released cutoff. The dotted line is the minimum. The table is `native_objective.csv` in the same directory.

## What the extra two fits were

After the first ten embeddings, the curve was flat through weight 0.1 and elevated at weights 1 and 10. Weights 0.5 and 5, seed 0, PCA task, were specified to locate that rise and were both run. The log is `research/checkpoint17a/logs/usps_prespecified_050_5.log`. Both exited 0. Wall time was 164 seconds and 163 seconds, from 3:31 PM to 3:37 PM Pacific on 10 December 2026, with pairs already cached. Their embeddings, the small saved models, and the scatter plots are under `research/checkpoint17a/archive/usps/results/`.

The full 47-weight by 5-seed grid was not started. The remaining holes are weights 0.002–0.009, 0.02–0.09, 0.2–0.4, 0.6–0.9, 2–4, 6–9, and 20–100, seeds 2–4 at every weight, and seed 1 at weights 0.5, 1, 5, and 10. Those holes are not required to see that the cutoff and the plateau disagree at weight 0.1. They are required for a reproduction of the paper's 235-embedding pool.
