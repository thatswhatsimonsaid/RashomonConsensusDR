# REDR diversity visual summary

This note rereads stored results from Checkpoints 2 and 4 and 6–11. It does not train new embeddings. The question is whether the failure of Rashomon-filtered consensus is explained by too few distinct embeddings, by geometric diversity that does not carry complementary latent information, by an epsilon threshold that does not change the pool, or by a consensus algorithm that fails when the pool really is complementary.

The stored comparisons support a specific reading. The empirical pools vary geometrically. That variation does not consistently split the latent axes the way a planted complementary control does. At the prespecified 5% band the filter rarely changes membership, and where a Rashomon CoMDS fit was actually stored it does not improve on unrestricted CoMDS. Full CoMDS is usually worse than the trustworthiness-selected embedding. The planted square is the setting in which consensus beats the best single view.

## Note for Hayden and Tiffany

The stored Checkpoints 1–13 do not show a gain from Rashomon-filtered consensus on trained dimensionality-reduction pools. The pools are not copies of one embedding. On the Checkpoint 9 S-curve, three replications give mean 15-neighborhood Jaccard 0.823 within a configuration and 0.567 between configurations. The only near-copies, Jaccard at least 0.98, are t-SNE seeds. Twenty-five parametric UMAP restarts at zero observation noise keep 24.6 of 25 members at epsilon 0.05 and still contain 10.4 Procrustes-distinct solutions. That count describes the restarts, not the volume of a continuous Rashomon set. Epsilon at or below 0.005 sits inside the reference-loss standard error of 0.00115.

The geometric variation does not split the latent axes. Across 156 S-curve embeddings, nonlinear methods have median height-triplet accuracy 0.53–0.55, while their arc-triplet medians run from 0.74 to 0.87. Trustworthiness selects t-SNE in all six S-curve and Swiss-roll replications. A planted square, whose u-only and v-only views do split the two axes, is the control that behaves differently: specialist CoMDS beats the lowest-structural-loss view by 0.106 to 0.158 in all four replications.

On trained data the 5% band rarely changes the pool. Full CoMDS minus the trustworthiness-selected embedding is negative in 8 of 9 replications, from −0.0825 to +0.009; the positive value is the single nuisance replication. Where a Rashomon CoMDS fit was stored, its difference from unrestricted CoMDS lies between −0.010 and +0.0027. Checkpoints 11–13 contain no CoMDS fits. Checkpoint 9 and 11 coordinates are not in the repository, so the gallery uses the committed Checkpoint 2 S-curve.

## Sources and sample sizes

| Comparison | Stored table | Replications | What is in the pool |
| --- | --- | --- | --- |
| Panel A and the S-curve / Swiss scatter | `results/checkpoint9/cross_objective/` | 3 seeds per manifold (5100–5102, 5200–5202, 5300–5302) and 1 nuisance seed (5400) | 52 embeddings per manifold seed: 8 algorithms, 20 configurations, usually 3 seeds. Nuisance seed: 20 embeddings |
| Panel C | `results/checkpoint11/observation_noise/membership.csv` | 5 | 25 parametric UMAP restarts, one objective, at each observation-noise level |
| Panel D, trust and LoCoMDS gaps | Checkpoint 9 `consensus.csv`; Checkpoint 8 `consensus.csv` | 7 Checkpoint 9 rows with a balanced triplet, plus 1 S-curve and 1 Swiss roll from Checkpoint 8 | Digits have no balanced triplet and are omitted |
| Panel D, Rashomon minus full | Same files, plus Checkpoint 6 `parametric.csv` | 5 Checkpoint 9 rows that contain `hierarchical_comds`, 2 Checkpoint 8 rows, 1 Checkpoint 6 row | Checkpoint 9 seed 5100 has no hierarchical row. Checkpoints 11–13 did not fit CoMDS |
| Planted control | `results/checkpoint4/complementary/sweep_all.csv` and `candidates_all.csv` | 4 | Square condition only. The long condition is not used |
| Gallery | `redr/results/checkpoint2/s_curve/` | 1 dataset, 400 points | 27 stored embeddings and the full-pool CoMDS `gspace.csv` |

Checkpoint 9 overlap is the pointwise 15-neighborhood Jaccard in `docs/METRICS.md`: the mean over points of \(|A_i \cap B_i| / (2k - |A_i \cap B_i|)\), with \(k = 15\). Checkpoint 11 neighborhood disagreement is one minus a different quantity, the Jaccard index of the two symmetrized 15-nearest-neighbor graphs. The two numbers are not pooled.

Membership is `membership_mask` in `redr/redr/rashomon.py`. Inside one objective, a candidate is kept when its loss is at most \(L^\star + \varepsilon \max(|L^\star|, 10^{-8})\). Epsilon 0 keeps numerical ties. Epsilon infinity keeps every finite loss. Native losses are never pooled across algorithms or configurations. This relative band is not the additive \(\delta\) in the Rashomon-set definition used by the source papers.

Balanced intrinsic triplet accuracy is triplet order after each latent axis is centered and divided by its standard deviation. Trustworthiness at \(k = 10\) is the selection score in Checkpoints 8 and 9. Latent coordinates are used only to score embeddings after selection.

Distinct solutions in Panel C are connected components of the 25 restarts under Procrustes RMSE below 0.05, after centering, RMS scaling, and orthogonal Procrustes, reflections included. The component count is a property of those restarts.

## Figure 1

`results/diversity_summary/main_figure.pdf` is the vector figure. `main_figure.png` is the same drawing at 300 dpi.

### Panel A — pairwise neighborhood similarity

The heatmap is every pair among the 52 Checkpoint 9 S-curve embeddings at data seed 5100, ordered by algorithm and then configuration. Diagonal blocks are seeds of one configuration. Off-block cells are different configurations or different algorithms.

For that seed the mean pointwise 15-neighborhood Jaccard is 0.845 within a configuration, 0.575 between configurations of the same algorithm, and 0.554 between algorithms. Across the three S-curve seeds the same three means are 0.823, 0.567, and 0.548. Swiss roll: 0.829, 0.517, and 0.489. Digits: 0.738, 0.407, and 0.374.

The near-copies are specific. In every one of the nine manifold replications, the pairs with Jaccard at least 0.98 are exactly the three t-SNE perplexities, and all three seed pairs within each perplexity. That is 9 pairs out of 48 within-configuration pairs per replication. No between-configuration pair reaches 0.98. UMAP, InfoNCE, and the other algorithms have high within-configuration overlap, and their seeds are not copies at this threshold. PCA is the dark corner of the heatmap: one embedding, low overlap with the nonlinear methods, and the S-curve embedding with the highest height-triplet accuracy.

### Panel B — latent geometric complementarity

Each point is one stored embedding. Color is the algorithm. Marker shape is the neighborhood or perplexity setting, with a separate marker for negative t-SNE spectrum 1 and for PCA. Black stars are the maximum-trustworthiness embedding in each replication. All six stars on the S-curve and Swiss roll are t-SNE.

On the S-curve the nonlinear cloud sits at high arc-triplet accuracy and height-triplet accuracy near one half. Method medians for the nonlinear algorithms: arc 0.74–0.87, height 0.53–0.55. The highest height-triplet accuracy among those 153 nonlinear embeddings is 0.666. PCA, three embeddings, has median arc 0.647 and median height 0.662. The trustworthiness-selected t-SNE embeddings have height-triplet accuracy 0.561, 0.552, and 0.540. Selection by trustworthiness lands in the arc-preserving cloud.

The Swiss-roll panel uses the same generator family as the Checkpoint 9 study. It is not the Checkpoint 6 paper generator. Both axes sit near 0.55–0.65 for most methods. There is no arm of arc specialists against an arm of height specialists.

The right-hand panel is the Checkpoint 4 planted square, four replications, drawn on its own axes. These are constructed views, not trained dimensionality reduction. U-only views have median u-triplet accuracy 0.938 and median v-triplet accuracy 0.510. V-only views have medians 0.506 and 0.904. Joint views sit near 0.70 on both axes. That split is what complementary latent recovery looks like in these experiments. The trained clouds do not have it.

### Panel C — epsilon and effective diversity

The curves are the Checkpoint 11 parametric UMAP pool at observation noise zero, mean and standard deviation over five replications. The horizontal axis is the prespecified grid, with the last tick keeping every finite loss. The shaded ticks, epsilon 0, 0.001, and 0.005, have absolute tolerance 1e-8, 0.00021, and 0.00107. The mean standard error of the reference loss, from the stored negative-sample evaluations, is 0.00115. Those three bands are inside that uncertainty. Epsilon 0.01 has tolerance 0.00213, and epsilon 0.05 has tolerance 0.0107.

At epsilon 0.05 the pool keeps on average 24.6 of 25 restarts (range 23–25). Those retained restarts form 10.4 distinct components (range 7–14). Mean pairwise Procrustes RMSE is 0.232. Mean graph-Jaccard disagreement is 0.174. At epsilon 0 the rule keeps the unique minimizing restart, so pairwise Procrustes and disagreement are undefined. Widening the band from 0.05 to the full set changes the retained count from 24.6 to 25 and the distinct count from 10.4 to 10.8. The geometric diversity is already inside the 5% band. The band is not what creates it, and the 25 restarts are not a measurement of the volume of the continuous Rashomon set.

The same 5% rule applied within each Checkpoint 9 configuration, without pooling losses, keeps on average 98.6% of candidates across 144 configuration groups. Five groups drop a seed: two UMAP \(k = 5\) groups on the S-curve and three UMAP or PaCMAP groups on the Swiss roll. Digits keep every candidate in every configuration.

Across the five Checkpoint 11 noise levels, the retained fraction at epsilon 0.05 has means 0.984, 0.992, 0.944, 0.928, and 0.976. The panel shows the zero-noise pool so the epsilon axis is not mixed with the noise axis.

### Panel D — consensus gaps

Each point is one replication. The vertical axis is a paired difference in balanced intrinsic triplet accuracy.

Full CoMDS minus the trustworthiness-selected embedding, nine replications with a stored balanced score: −0.0380, −0.0825, −0.0115 on the S-curve; −0.0080, −0.0155, −0.0220 on the Swiss roll; +0.0090 on the nuisance S-curve; −0.0160 and −0.0165 in the single Checkpoint 8 S-curve and Swiss-roll pools. Eight of the nine differences are negative.

LoCoMDS minus the same selected embedding: −0.0300, −0.1100, −0.0250, 0, −0.0095, −0.0120, −0.0180 in Checkpoint 9, and −0.0260 and −0.0100 in Checkpoint 8. Eight are negative and the nuisance difference is zero.

Rashomon CoMDS minus unrestricted CoMDS, only where both fits were stored: +0.0015 and −0.0010 on Checkpoint 9 S-curve seeds 5101 and 5102; −0.0005, −0.0100, and +0.0020 on the three Swiss-roll seeds; 0 and 0 in Checkpoint 8, where the 5% band kept the same 15 embeddings and the stored scores match; +0.0027 in Checkpoint 6, where the band kept 26 of 30 views on the paper Swiss roll. Checkpoint 9 seed 5100 has no `hierarchical_comds` row in the committed table, so that replication is absent from this contrast rather than filled in. Digits have a blank balanced triplet. Checkpoints 11, 12, and 13 did not fit CoMDS.

The green points are the planted square. Specialist uniform CoMDS minus the single view with the lowest structural loss: +0.106, +0.158, +0.148, and +0.116. The structural-loss pick is the selection rule stored for that control. It is not a trustworthiness pick. All four differences are positive. Consensus can use complementary views when the pool is built that way.

Checkpoint 6 is only in the third column. Its `best_*` rows are the lowest native loss in each method, and the candidate table does not store a trustworthiness-selected balanced score. Checkpoint 6 also uses the paper Swiss-roll generator, so it is not pooled with the Checkpoint 9 Swiss-roll embeddings.

## Figure 2 — embedding gallery

`results/diversity_summary/embedding_gallery.pdf` and `embedding_gallery.png`.

Checkpoint 9 and Checkpoint 11 saved embedding arrays as `*.npy` under `results/`. That pattern is gitignored, and those arrays are not in this checkout. Retraining them would violate the constraint of this summary. The gallery therefore uses the Checkpoint 2 S-curve whose coordinates were committed: `make_s_curve` with 400 points, noise 0.05, and seed 0. The stored `context.npz` matches that generator to absolute error below \(10^{-7}\). Height is the second uniform draw in that generator; the stored latent vector is the arc parameter only. Both were checked against the generator before plotting.

The five columns, from stored coordinates:

| Column | Stored object | Role |
| --- | --- | --- |
| Lowest UMAP loss | `umap_s1_l0_e200`, native loss 0.1923 | Lowest native loss among UMAP at \(\lambda = 0\). The 5% band keeps all three of those seeds |
| Most different retained | `umap_s0_l0_e200`, native loss 0.1963 | Lowest pointwise 15-neighborhood Jaccard to the first column inside that same-objective band: 0.771 |
| Highest trustworthiness | `umap_s1_l1_e200`, trustworthiness 0.9981 | Maximum trustworthiness in the 27-embedding pool. \(\lambda = 1\) is a different objective |
| Full-pool CoMDS | `fits/c8dcda33a8501b95/gspace.csv` | The stored uniform CoMDS fit of all 27 views. Mixed objectives, not a Rashomon subset |
| Noiseless intrinsic | arc and height from the matched generator | Reference coordinates, not a trained embedding |

Each embedding is drawn twice, once colored by arc and once by height. For display only, each coordinate matrix was centered, scaled, and orthogonally aligned to the intrinsic plane. That alignment is not used for membership or for the scores in Figure 1. Visually, arc color runs along the curve in the trained columns. Height color is scrambled in the lowest-loss column, partly ordered in the most different retained seed, and more ordered in the trustworthiness-selected \(\lambda = 1\) embedding and in the full-pool CoMDS map. The intrinsic panel is a rectangle with both colors clean. The retained alternative to the lowest-loss UMAP is another UMAP of the same objective, overlap 0.771, not a height-only complement.

## Answers to the four questions

**Are there too few distinct embeddings?** Within one configuration, seeds are similar, and t-SNE seeds are near-copies. Across configurations and algorithms the Checkpoint 9 pools are not small: between-configuration Jaccard is about 0.52–0.57 on the manifolds and 0.41 on digits. Inside the zero-noise UMAP restart pool, epsilon 0.05 keeps almost every restart and those restarts still form about 10 distinct components out of 25. The pool has geometric variety. It is a small set of optimizer restarts, not an enumerated continuous Rashomon set.

**Is the geometric diversity failing to preserve complementary latent information?** On the trained manifolds, yes. Neighborhood disagreement and between-configuration Jaccard are real, and the individual embeddings still miss the same axis. Nonlinear S-curve embeddings recover the arc and sit near chance on height. Trustworthiness selects from that cloud. The planted square shows the split that would count as complementary recovery, and the trained scatters do not contain it. Disagreement by itself is not evidence of useful diversity.

**Is the epsilon threshold inactive?** At 5%, nearly. It keeps 98.6% of Checkpoint 9 candidates inside their own configuration and 24.6 of 25 UMAP restarts at zero noise. The Checkpoint 8 5% consensus score matches the unrestricted score because the membership sets match. Thresholds at or below 0.005 are narrower than the reference-loss evaluation uncertainty, so those tighter membership counts are not a separate finding. An inactive band is the same estimator as the unfiltered pool. It is not an independent estimate of a Rashomon effect.

**Does the consensus algorithm fail to exploit genuinely complementary embeddings?** On the trained pools, full CoMDS and LoCoMDS do not improve on the trustworthiness-selected embedding, in samples of nine replications. On the planted square, specialist CoMDS improves on the best single view in four of four replications. The algorithm is able to use complementary views in the control that contains them. The trained lists do not contain that structure, so the consensus gap on trained data is not evidence that CoMDS cannot exploit complementarity.

Loss diversity, geometric diversity, and useful complementarity are three different facts in these tables. Loss spans inside a configuration are usually inside 5%, which is why the band is quiet. Geometric disagreement between configurations is substantial. Complementary axis recovery shows up in the planted control and does not show up in the trained scatters.

## Limitations

- No new dimension-reduction fit was run. Missing coordinates and missing consensus rows stay missing.
- Checkpoints 11–13 have no CoMDS or LoCoMDS fit. Their diversity results are not consensus gaps.
- Checkpoint 9 seed 5100 does not contain a hierarchical CoMDS row. The five hierarchical differences are the committed rows only.
- Digits have no two-dimensional latent coordinates, so balanced triplet accuracy is blank and those replications are absent from Panel D.
- Panel D has nine trained replications for the trustworthiness contrast and eight for the Rashomon contrast, plus four planted replications. These are the stored paired differences, not a power calculation.
- Checkpoint 6 enters only the Rashomon-minus-full contrast, on the paper Swiss-roll generator, one replication.
- The gallery is a different S-curve draw from the Checkpoint 9 seeds. It is the draw whose coordinates were committed.
- Panel A and Panel C use different neighborhood aggregations, both at \(k = 15\), and the captions keep them separate.
- The distinct-component count uses a Procrustes threshold of 0.05 chosen in the Checkpoint 11 configuration. A different threshold would change the count. It would not turn 25 restarts into a volume.
