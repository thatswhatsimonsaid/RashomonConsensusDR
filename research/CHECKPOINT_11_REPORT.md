# Checkpoint 11 — Observation noise, Rashomon diversity, and consensus

Pilot, 2 December 2026 (America/Los_Angeles). One manifold and one objective. No consensus fit. Checkpoints 1–10 are unchanged.

**Recommendation: stop this design.** Observation noise makes parametric UMAP restarts more geometrically scattered, and it makes latent recovery worse for the whole pool, including the best restart. The extra scatter does not hand different latent neighborhoods to different embeddings. The prespecified consensus gate stayed closed. A matched-budget alignment sweep, the procedure in Sun, Huang, Parikh, and Rudin, also does not produce a set of equally good complementary embeddings.

The audit note was written before these fits: [`CHECKPOINT_11_AUDIT.md`](CHECKPOINT_11_AUDIT.md).

## Audit

Definition 3.1 in Sun, Huang, Parikh, and Rudin (arXiv:2604.00485) is additive. θ is in the loss Rashomon set when L_DR(X, F_θ) ≤ L_DR(X, F_θ*) + δ. δ is an absolute gap. The paper also defines a soft-Jaccard graph set. This pilot uses the loss view.

Their collection of 235 embeddings per task is 5 seeds times 47 alignment weights λ, not 25 restarts of one objective. They inspect loss curves and apply a cutoff. The vendored template stores 0.01, and `experiment_2.py` drops files whose label-weight field exceeds that cutoff. Changing λ changes the training loss: in CNE it multiplies a PCA cosine term. Embeddings share an objective only after that term is removed. For every method except parametric PaCMAP, `experiment_1_metrics.py` multiplies λ by 10,000 before it looks up the saved file, and the paper says that factor is applied at training time.

Checkpoints 8–10 fit three seeds at k = 15 and λ = 0. The widest primary native span was at most 0.022, so a 5% band kept every candidate. Those pools are not the paper’s sweep, and 25 seeds of one objective are not a uniform sample of the continuous set.

`membership_mask` uses a multiplicative band, L ≤ L* + ε max(|L*|, 1e-8). At a reference loss near 0.22, ε = 0.05 is an absolute gap of about 0.011. That is not Definition 3.1. The absolute tolerance is stored on every membership row. ε = 0 keeps ties within 1e-8. ε = ∞ keeps every finite loss.

The trainers already accept `label_weight`. No vendor file was edited. The primary pool is 25 restarts at implemented weight 0, on one frozen neighborhood graph per dataset. A second generator, on replication 0 at σ = 0 and σ = 0.20, uses implemented weights {0, 10, 100, 1000, 10000}, which are {0, 0.001, 0.01, 0.1, 1} after the paper’s factor of 10,000, with five seeds each.

## Hypotheses

H1. Observation uncertainty increases empirical Rashomon diversity. Measured, not assumed.

H2. Extra diversity is either complementary geometry or shared distortion. These are distinguished by latent-axis recovery and by whether two embeddings preserve different latent neighborhoods.

H3. Rashomon-filtered CoMDS or LoCoMDS beats both unrestricted consensus and an observably selected embedding. Tested only if H1 and H2 produce a real complementary phenomenon. A negative here describes this generator and this dataset.

## Design

S-curve, n = 300, five replications, data seeds 11000–11004. The latent arc and height are drawn once per replication. Each noise level adds an independent standard-normal field. The scale s is the root-mean-square of the centered clean coordinates (mean s = 0.952 across replications). X(σ) = X_clean + σ s E. σ = 0 leaves the clean cloud unchanged. Noise seeds are 21000 + 100 × replication + the noise index.

The trainer sees standardized noisy coordinates and a 2-d PCA target. The latent coordinates are not passed in. All 25 seeds of one dataset share one symmetrized exact 15-nearest-neighbor graph. Earlier checkpoints rebuilt an Annoy graph per seed; the differences here are optimization, not a changing approximate graph.

Objective. Parametric UMAP, k = 15, alignment weight 0, 200 epochs, early exaggeration off, 5 negatives. The schedule is the one checked in Checkpoint 8. Reference loss is the vendored contrastive loss with the alignment term removed, frozen positives, and 32 shared negative draws. A one-fit check, before the pilot, found a per-draw standard deviation of about 0.005, so 32 draws put the standard error near 0.001. The ε grid was not changed.

ε ∈ {0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, ∞}. Two restarts count as the same solution when Procrustes RMSE, after centering, RMS scaling, and orthogonal alignment including reflections, is below 0.05. That threshold was fixed in the config before the scores. The mean Procrustes distance is reported beside the count. A point is an exclusive latent neighborhood when one embedding preserves at least 0.20 more of its balanced-latent 15-neighborhood than the other. Consensus was allowed only if, at some σ, the replication mean of the ε = 0.05 set had at least 2 distinct solutions, mean Procrustes at least 0.05, and mean exclusive share at least 0.10 in both directions.

Primary metric: balanced intrinsic triplet accuracy against the noiseless latent coordinates, 2000 triplets, seed 8000 + replication. A second draw, seed 9000 + replication, estimates sampling variability. Trustworthiness and continuity are reported against the noisy standardized observations and, separately, against the clean standardized observations. Neighborhood preservation is at k = 5, 15, and 30.

## What was run

625 UMAP fits: 5 replications × 5 noise levels × 25 seeds. Mean fit time 15.9 seconds. Sum of fit times 2.76 hours. Wall clock with 3 workers, 55.4 minutes. An early sample of the three worker processes was about 2.8 GB RSS combined. Scoring the 625 embeddings took 153 seconds. The summary took 75 seconds. The alignment sweep added 40 fits and finished in 239 seconds of wall clock, including its scores. No cluster job was submitted.

Config: [`experiments/study14_observation_noise/config.yaml`](../experiments/study14_observation_noise/config.yaml). Runner: `redr/scripts/run_observation_noise.py`. Tables: [`results/checkpoint11/observation_noise`](../results/checkpoint11/observation_noise).

## Nearest-neighbor edges

Fraction of directed 15-nearest-neighbor edges that differ from the clean cloud, mean of five replications. The standardized column is the graph the trainer sees.

| σ | Standardized edge change | Raw edge change |
| ---: | ---: | ---: |
| 0 | 0 | 0 |
| 0.05 | 0.128 | 0.118 |
| 0.10 | 0.232 | 0.213 |
| 0.20 | 0.403 | 0.380 |
| 0.40 | 0.642 | 0.619 |

Replication standard deviations are at most 0.023. σ = 0.05 already replaces about one edge in eight. σ = 0.40 replaces about two thirds.

## Membership

The reference loss rises with noise: mean 0.217, 0.218, 0.221, 0.230, 0.255. The within-pool span is 0.0087, 0.0094, 0.0118, 0.0171, 0.0098. The span is largest at σ = 0.20 and is back near the clean-data span at σ = 0.40, while every embedding is worse. The per-draw standard deviation stays about 0.0065, and the standard error of the 32-draw mean stays about 0.0012.

ε = 0.001 and ε = 0.005 have absolute tolerances of about 0.0002 and 0.0011. Those rows are inside evaluation noise and are not treated as resolved membership. ε = 0.02 (tolerance about 0.004) and above are larger than that noise.

Fraction of the 25 restarts retained, mean of five replications:

| ε | σ = 0 | 0.05 | 0.10 | 0.20 | 0.40 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.04 | 0.04 | 0.04 | 0.04 | 0.04 |
| 0.02 | 0.51 | 0.50 | 0.46 | 0.31 | 0.73 |
| 0.05 | 0.98 | 0.99 | 0.94 | 0.93 | 0.98 |
| 0.10 and above | 1.00 | 1.00 | 1.00 | 0.99–1.00 | 1.00 |

ε = 0 keeps one embedding per pool, the numerical minimum. The 5% band still keeps almost every restart, as it did with three seeds in Checkpoints 8 and 9. Noise does not open a wide loss gap inside this objective. From ε = 0.10 upward the retained set is the full pool, so those values are one membership set.

![Fraction of 25 UMAP restarts inside each epsilon band](../results/checkpoint11/observation_noise/figures/membership_curves.png)

Newly admitted embeddings do not raise the best balanced triplet. The gap between the best balanced score in the newly admitted slice and the best score in the next-smaller band is negative at every resolved ε, in the mean across replications. Widening the band adds worse embeddings.

One cell is the exception and does not survive a look at the replications. At σ = 0.40 and ε = 0.005, replication 3 has a new-member gap of +0.120 because the lowest loss (seed 19, balanced triplet 0.660) is 0.0005 below seed 21 (balanced triplet 0.780). That gap is smaller than the evaluation standard error of 0.0012. The other four replications at the same cell have gaps of −0.001, +0.018, +0.003, and −0.001. It is a loss-versus-fidelity tie inside evaluation noise, not a stable gain from a wider band.

## Geometric diversity and latent recovery

Mean over the 25 restarts and then over five replications. Distinct solutions use the frozen Procrustes threshold of 0.05. Neighborhood disagreement is one minus the graph Jaccard at k = 15.

| σ | Loss span | Distinct | Mean Procrustes | Rank disagreement | Balanced mean | Balanced best | Arc | Height |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0087 | 10.8 | 0.238 | 0.044 | 0.783 | 0.813 | 0.896 | 0.549 |
| 0.05 | 0.0094 | 13.2 | 0.251 | 0.050 | 0.782 | 0.814 | 0.890 | 0.552 |
| 0.10 | 0.0118 | 14.8 | 0.291 | 0.075 | 0.771 | 0.810 | 0.872 | 0.550 |
| 0.20 | 0.0171 | 15.8 | 0.353 | 0.132 | 0.747 | 0.800 | 0.833 | 0.545 |
| 0.40 | 0.0098 | 19.4 | 0.413 | 0.222 | 0.696 | 0.753 | 0.730 | 0.557 |

The standard deviation of the balanced triplet across the 25 seeds stays between 0.019 and 0.028. The mean absolute gap between the two triplet draws is 0.013, so that seed-to-seed fidelity spread is barely above triplet sampling noise.

Paired within replication, σ = 0.40 minus σ = 0: mean Procrustes rises in all five replications (mean change +0.175, range +0.067 to +0.227). Balanced-triplet mean falls in all five (mean change −0.086, range −0.118 to −0.060). Arc falls in all five (mean change −0.166). Height changes by between −0.016 and +0.039 (mean +0.007).

![Loss span, Procrustes distance, and fidelity spread against noise](../results/checkpoint11/observation_noise/figures/variation_vs_noise.png)

![Mean and best latent recovery against noise](../results/checkpoint11/observation_noise/figures/fidelity_vs_noise.png)

Trustworthiness at k = 15 against the noisy observations stays high, 0.995 down to 0.972. Against the clean observations it falls from 0.995 to 0.907. Neighborhood preservation at k = 15 against the clean cloud falls from 0.826 to 0.355, and against the balanced latent coordinates from 0.594 to 0.307. Continuity at k = 15 against the clean cloud falls from 0.990 to 0.898. The embeddings follow the noisy graph. The clean geometry is what they lose.

The farthest pair inside the 5% band has exclusive latent-neighborhood shares of about 0.01 in each direction, at every noise level. The gate required 0.10. Those pairs can differ by Procrustes RMSE of 0.3 to 0.8, and some of them trade a lower arc score for a slightly higher height score, but the height score stays near 0.55 to 0.64 and the balanced score of the distant embedding is worse than the low-loss embedding. Height was never recovered by this objective, with or without noise.

![Replication 0. Color is the latent arc. The right-hand embedding is farthest in Procrustes from the lowest-loss embedding.](../results/checkpoint11/observation_noise/figures/example_embeddings.png)

Classification, using the labels fixed before the fits:

- More geometrically distinct optimizer outputs, including at σ = 0, and more of them as the neighborhood graph breaks.
- Not more loss diversity that a 5% band can see. The band remains almost inactive.
- Not greater fidelity. The best and the mean fall together.
- Shared deterioration of arc recovery. Height stays near chance for the pool.
- Not complementary latent neighborhoods. The exclusive-share gate is closed at every σ.

H1 holds for the geometry of these 25 restarts and does not hold for the size of a tight loss band. H2 is shared distortion, not complementary information. H3 was not tested.

## Alignment sweep versus restarts

Replication 0 only, σ = 0 and σ = 0.20. Twenty-five restarts at weight 0, compared with five seeds at each of the five implemented weights. Every embedding is scored with the unregularized reference loss.

| Pool | σ | Loss span | Kept at ε = 0.05 | Distinct in the kept set | Mean Procrustes of the kept set |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25 restarts, weight 0 | 0 | 0.0078 | 25 | 12 | 0.227 |
| Sweep, weights 0–10000 | 0 | 0.0472 | 10 | 9 | 0.271 |
| 25 restarts, weight 0 | 0.20 | 0.0120 | 23 | 16 | 0.332 |
| Sweep, weights 0–10000 | 0.20 | 0.0479 | 10 | 9 | 0.363 |

The sweep’s 5% band keeps implemented weights 0 and 10 only. Weights 100, 1000, and 10000 sit above the band. Inside those large weights the five seeds have a loss span of about 0.0004: regularization makes restarts agree. Mean balanced triplet at σ = 0 goes from 0.766 at weight 0 to 0.752 at weight 10000, while arc falls from 0.907 to 0.690 and height rises from 0.531 to 0.627. That is a path toward the PCA target, and the loss cutoff removes it. The paper’s filename cutoff of 0.01, applied to the implemented weight, would keep only weight 0, because the next file is named 10. Applied to the unscaled λ it would keep 0 and 0.001, which on these two datasets is the same pair the 5% reference-loss band kept. Twenty-five restarts already cover at least as many near-optimal shapes as that retained sweep.

## Consensus

Not run. `diagnostic_gate.json` has `run_consensus: false` at every noise level. The 5% sets are geometrically split, and the exclusive neighborhood share stays near 0.01. Phase 9 said not to aggregate when diversity rises and fidelity falls together. There is no CoMDS or LoCoMDS number in this checkpoint, and no comparison with a trustworthiness-selected embedding, because that comparison was conditional.

## Limitations

- One manifold, one objective, n = 300, five replications. This does not say that every DR loss on every dataset has the same optimizer scatter.
- Twenty-five seeds are twenty-five optimizer outputs on one frozen graph. They are not the volume of the continuous Rashomon set.
- ε ≤ 0.005 is inside the reference-loss standard error. Those membership counts are reported and not interpreted.
- The distinct-solution count depends on the threshold 0.05. The mean Procrustes distance does not, and it tells the same story.
- The alignment sweep uses five of the paper’s 47 weights, on one replication and two noise levels. It is a budget-matched check, not a reproduction of the 235-embedding figure.
- The training graph is an exact symmetrized 15-nearest-neighbor graph. Checkpoint 8 used Annoy. Seed differences are not comparable across that choice.
- Negative t-SNE, NCVis, InfoNCE, PaCMAP, and the Swiss roll were not fit. The stop rule does not ask for them after a shared-distortion result.

## Next experiment

Do not add noise levels, do not retune ε, and do not run a 25-replication confirmation of this design. Do not fit CoMDS on these pools in order to look for a favorable cell. The mechanism this checkpoint asked about — observation noise creating near-optimal embeddings that carry different recoverable geometry — is not present for parametric UMAP on the S-curve.

A later experiment would have to change the candidate generator. More seeds of the same loss, or the same noise grid on a second objective, repeat a design that already separates geometric scatter from useful diversity. The paper’s remaining unused piece is the graph Rashomon set, built from many low-loss embeddings and then reduced to edges that agree. That is a different question from whether noise enlarges a loss band.
