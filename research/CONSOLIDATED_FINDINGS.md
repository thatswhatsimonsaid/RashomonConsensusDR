# Consolidated findings

Each claim points at a committed table or figure. Exploratory means the comparison was not locked before looking at a later outcome on the same runs. Confirmatory means a frozen repeat. Planted means the embeddings were geometric perturbations, not the output of UMAP, t-SNE, Isomap, or PaCMAP.

## The integration returns a consensus embedding

Finding. Python can filter a candidate table and obtain a finite CoMDS or LoCoMDS embedding from the unmodified R package.

Evidence. Checkpoint 1, Iris, Swiss roll, and a 200-point MNIST subset. Every consensus call returned a finite stress. [`redr/REPORT.md`](../redr/REPORT.md).

Limitation. Finite stress is not a quality claim. The MNIST subset was not trained long enough to separate digits.

Reproducibility. `PYTHONPATH=redr python redr/scripts/verify_bridge.py`. Re-run during consolidation: CoMDS stress 0.320, LoCoMDS stress 0.303.

## Native loss is not intrinsic quality

Finding. A method-specific probe can keep an embedding with worse trustworthiness than one it rejects.

Evidence. Checkpoint 1 Swiss roll, PaCMAP probe. [`redr/REPORT.md`](../redr/REPORT.md). Checkpoint 2 plots native loss against trustworthiness in [`redr/results/checkpoint2/s_curve/figures/native_loss_vs_trustworthiness.png`](../redr/results/checkpoint2/s_curve/figures/native_loss_vs_trustworthiness.png).

Limitation. One Swiss-roll setting. The later trained grids still show the same split: small native spans, and trustworthiness ranking a different embedding than the balanced triplet.

## A tight band can help when every method contains bad draws

Finding. On planted squares, a 5% within-method band beat unrestricted CoMDS when bad draws sat inside every method and the score tracked error. Gibbs weights on the full pool matched that gain.

Evidence. Exploratory factorial, quality `severe`, diversity `identical`, informative score, 4 replications, seeds 11000–11003. Band minus unrestricted about +0.042 (4 of 4). Band minus Gibbs about −0.009 (0 of 4). [`research/CHECKPOINT_7_REPORT.md`](CHECKPOINT_7_REPORT.md), [`results/checkpoint7/quality_diversity/summary.csv`](../results/checkpoint7/quality_diversity/summary.csv).

Figure. [`results/checkpoint7/quality_diversity/figures/quality_diversity_deltas.png`](../results/checkpoint7/quality_diversity/figures/quality_diversity_deltas.png). Bars are mean differences of balanced triplet accuracy across 4 replications. They are not confidence intervals.

Confirmatory repeat. Seeds 21000–21003, same cell, about +0.035 versus the full pool and −0.002 versus Gibbs. [`results/checkpoint7/confirm/summary.csv`](../results/checkpoint7/confirm/summary.csv).

Limitation. The embeddings are perturbations of a square, \(n = 80\). The result did not appear in the trained pools of Checkpoints 8 and 9, where native spans stayed below 5%.

## The same band builds a bad majority

Finding. When one method is a systematic mis-pairing and its own members agree, a relative band keeps that method. Uniform CoMDS then follows it. Giving each method equal weight on the same retained set removes the collapse.

Evidence. Exploratory, quality `high`, diversity `harmful`, informative score, 4 replications. Band 0.530 against unrestricted CoMDS 0.933 (−0.403, 0 of 4). Method-balanced weights on that retained set scored 0.924. The oracle band, which uses latent error inside each method, still scored 0.671. [`results/checkpoint7/quality_diversity/summary.csv`](../results/checkpoint7/quality_diversity/summary.csv).

Figure. [`results/checkpoint7/quality_diversity/figures/harmful_high_gallery.png`](../results/checkpoint7/quality_diversity/figures/harmful_high_gallery.png). One replication of the planted harmful pool, not a trained DR method.

Epsilon. On that cell, epsilon 0.05 was worse than epsilon 0 and worse than keeping everyone. [`results/checkpoint7/quality_diversity/figures/epsilon_curves.png`](../results/checkpoint7/quality_diversity/figures/epsilon_curves.png).

A trained-plus-planted check. Swiss roll, seeds 3000–3003, \(n = 180\), with a row-permuted t-SNE family stored as its own method. The 5% band kept all four permuted embeddings in 4 of 4 replications. Balanced triplet 0.599 against unrestricted 0.638 and a trim at 0.675. [`research/CHECKPOINT_7_REPORT.md`](CHECKPOINT_7_REPORT.md).

Limitation. The bad family was planted. Checkpoint 8 did not find a trained method that was homogeneously this wrong inside one objective.

## Planted complementary views can be combined

Finding. When views are built so that each holds a direction the other lacks, CoMDS beats the single view chosen by structural loss on the balanced triplet, and loses on trustworthiness.

Evidence. Exploratory, 4 replications. Square: all-view uniform CoMDS 0.956 against the best view 0.832. Long rectangle: 0.949 against 0.784. Stretched: 0.915 against 0.743. Hidden square: 0.717 against 0.698. Trustworthiness of the best view is higher in each condition. [`results/checkpoint4/complementary/summary.csv`](../results/checkpoint4/complementary/summary.csv). Between-view neighborhood overlap is 0.059 to 0.175. [`results/checkpoint4/complementary/diversity_summary.csv`](../results/checkpoint4/complementary/diversity_summary.csv).

Figure. [`results/checkpoint4/complementary/figures/rules_balanced.png`](../results/checkpoint4/complementary/figures/rules_balanced.png).

Limitation. These views are not trained embeddings. Checkpoint 5 could not recover the same gain with a rule that does not know the blocks. [`results/checkpoint5/discovery/`](../results/checkpoint5/discovery).

## The source-paper simulations do not show a Rashomon gain

Finding. On the An and Tang Swiss roll, unrestricted CoMDS of thirty parametric embeddings scored 0.750. The best InfoNCE embedding scored 0.792. The 5% band scored 0.753.

Evidence. One replication, seed 331. [`results/checkpoint6/parametric.csv`](../results/checkpoint6/parametric.csv). Gaussian mixture: adjusted Rand 1 for the strong methods and for consensus. [`results/checkpoint6/figures/gaussian_comparison.png`](../results/checkpoint6/figures/gaussian_comparison.png).

Limitation. One draw of each simulation. Not a 25-replication study. The Swiss roll generator is the paper generator in `paper_views.py`, not `manifolds.py`.

## Trained seeds of one objective are exchangeable

Finding. Three seeds of a fixed objective have native-loss spans of at most 0.022. A 5% band keeps every embedding, so the Rashomon consensus is the unrestricted consensus.

Evidence. Checkpoint 8, one Swiss roll, one S-curve, one digits subset. [`results/checkpoint8/natural_diversity/s_curve/regime.csv`](../results/checkpoint8/natural_diversity/s_curve/regime.csv) records `max_span` 0.022. On the S-curve the trustworthiness-selected InfoNCE embedding scores 0.804 balanced triplet accuracy and unrestricted CoMDS scores 0.788. On the Swiss roll the trustworthiness-selected embedding, NCVis, scores 0.562 and unrestricted CoMDS scores 0.546. The highest Swiss-roll triplet in that pool is a PaCMAP embedding at 0.606, which trustworthiness does not select. [`results/checkpoint8/natural_diversity/s_curve/consensus.csv`](../results/checkpoint8/natural_diversity/s_curve/consensus.csv), [`results/checkpoint8/natural_diversity/swiss/consensus.csv`](../results/checkpoint8/natural_diversity/swiss/consensus.csv).

Figure. [`results/checkpoint8/natural_diversity/figures/trust_ranges.png`](../results/checkpoint8/natural_diversity/figures/trust_ranges.png). Trustworthiness by method. One replication per data set.

Limitation. One data seed per manifold. Checkpoint 9 repeats the narrow-span finding across three seeds.

## Cross-objective disagreement is not complementary geometry

Finding. Different neighbor graphs, spectra, and perplexities disagree more than seeds do, and they do not preserve different intrinsic directions. Adding them to CoMDS lowers the S-curve balanced triplet relative to a fixed-objective pool and relative to one UMAP.

Evidence. Three replications. S-curve full-pool CoMDS 0.728, fixed-objective CoMDS 0.763, best default UMAP 0.778. Digits full-pool trustworthiness 0.895 against 0.956 for one t-SNE. The 5% band dropped at most two seeds and did not help. [`results/checkpoint9/cross_objective/`](../results/checkpoint9/cross_objective), [`research/CHECKPOINT_9_REPORT.md`](CHECKPOINT_9_REPORT.md).

Figures, three replications unless noted.

- [`results/checkpoint9/cross_objective/figures/within_between.png`](../results/checkpoint9/cross_objective/figures/within_between.png). Mean 15-neighborhood overlap and global distance disagreement, within a configuration, between configurations, and between algorithms.
- [`results/checkpoint9/cross_objective/figures/axis_recovery.png`](../results/checkpoint9/cross_objective/figures/axis_recovery.png). Mean arc triplet against mean height triplet. No configuration is high on both.
- [`results/checkpoint9/cross_objective/figures/membership.png`](../results/checkpoint9/cross_objective/figures/membership.png). Fraction kept by the within-configuration band. From epsilon 0.05 the fraction is above 0.97. This curve is computed from stored losses. It is not a set of new CoMDS fits.
- [`results/checkpoint9/cross_objective/figures/s_curve_gallery.png`](../results/checkpoint9/cross_objective/figures/s_curve_gallery.png). One S-curve replication, seed 5100, colored by arc and by height.

Limitation. Twenty configurations, not the full RashomonDR grid. The nuisance follow-up is one seed.

## Disagreement does not predict a consensus gain

Finding. On trained pools, full CoMDS minus the maximum-trustworthiness embedding is negative in 9 of 10 balanced-triplet comparisons. The same disagreement level in the planted factorial occurs with both signs. No selector was fit.

Evidence. [`results/checkpoint10/diagnostic/trained_pools.csv`](../results/checkpoint10/diagnostic/trained_pools.csv). The positive case is the nuisance S-curve, +0.009, with trustworthiness down 0.122. Quality-weighted CoMDS beats the trust-selected embedding in 0 of 8 stored comparisons. Seven are negative and the nuisance comparison is zero. LoCoMDS beats it in 0 of 10. Nine are negative and the nuisance comparison is zero.

Figures.

- [`results/checkpoint10/diagnostic/trained_disagreement.png`](../results/checkpoint10/diagnostic/trained_disagreement.png). Each point is one stored replication. The vertical axis is full CoMDS minus the trust-selected embedding, balanced triplet.
- [`results/checkpoint10/diagnostic/planted_disagreement.png`](../results/checkpoint10/diagnostic/planted_disagreement.png). Each point is a quality-by-diversity cell, mean of 4 replications, informative score. Color is the planted quality level.

Limitation. The diagnostic rereads earlier studies. It is not a new sample. Checkpoint 6 and Checkpoint 8 do not store every column the Checkpoint 9 tables do, so some cells in `trained_pools.csv` are blank.

## Observation noise scatters UMAP without adding recoverable geometry

Finding. On the S-curve, raising observation noise from 0 to 0.40 times the clean RMS increases the mean Procrustes distance among 25 parametric UMAP restarts in all five paired replications, and it lowers balanced triplet accuracy in all five. The 5% reference-loss band still keeps at least 93% of the restarts. The farthest pair inside that band does not preserve different latent neighborhoods. Consensus was not fit.

Evidence. [`research/CHECKPOINT_11_REPORT.md`](CHECKPOINT_11_REPORT.md). Paired changes and membership tables are in that report. Figures: [`results/checkpoint11/observation_noise/figures/fidelity_vs_noise.png`](../results/checkpoint11/observation_noise/figures/fidelity_vs_noise.png), [`results/checkpoint11/observation_noise/figures/variation_vs_noise.png`](../results/checkpoint11/observation_noise/figures/variation_vs_noise.png).

Limitation. One objective and one manifold, n = 300. Twenty-five seeds are optimizer outputs, not a continuous Rashomon set. ε ≤ 0.005 is inside the reference-loss standard error.

## Neighborhood agreement restates the observation graph

Finding. On the Checkpoint 11 UMAP restarts, the fraction of retained embeddings in which a pair is a 15-nearest neighbor does not identify latent neighbors better than the noisy observation graph. At zero noise it is less precise than that graph in all five replications. At noise 0.40 times the clean RMS it is more precise by 0.017 to 0.044, and 80% of the agreed edges are still noisy-observation neighbors. Precision there is 0.347. Requiring agreement also deletes complementary edges: on a planted arc-only view and a planted height-only view, unanimous support recovers 2.7% of the latent 8-nearest neighbors.

Evidence. [`research/CHECKPOINT_12_REPORT.md`](CHECKPOINT_12_REPORT.md). Table and figure: [`results/checkpoint12/graph_support/support_precision.csv`](../results/checkpoint12/graph_support/support_precision.csv), [`results/checkpoint12/graph_support/figures/support_precision.png`](../results/checkpoint12/graph_support/figures/support_precision.png). The three constructions are `redr/tests/test_graph_support.py`.

Limitation. Support was scored, not passed through CoMDS. The stopping rule in `analyze_graph_support.py` required a 0.05 precision margin at zero noise over both the observation graph and the trustworthiness-selected embedding. That margin was not met, so no consensus fit was run. The useful case, independent noise around the true embedding, is a synthetic construction and is not these UMAP restarts.

## Aggregation beats the best member only when errors bracket the target

Finding. The squared error of an average equals the mean member error minus the members' disagreement. The average beats the best member only when that disagreement exceeds the best member's advantage. The same two embeddings can satisfy the inequality at one target and fail it at another, so disagreement among embeddings does not identify a gain. A 5% loss band changes the average only when the losses spread by more than the tolerance. On the stored Checkpoint 11 UMAP distances the average is worse than the best member in 24 of 25 noise-by-replication cells.

Evidence. [`research/CHECKPOINT_13_REPORT.md`](CHECKPOINT_13_REPORT.md). Propositions 1 and 11 are algebraic. The stored-distance ratios are in [`results/checkpoint13/distance_ambiguity/distance_ambiguity_means.csv`](../results/checkpoint13/distance_ambiguity/distance_ambiguity_means.csv). One deterministic CoMDS run on complementary axis projections recovers the grid; two copies of one axis do not.

Limitation. The distance average is not the CoMDS estimator. The CoMDS check is one deterministic grid, not a sample of manifolds. No new trained embeddings were fit.

## What is not claimed

Continuous Rashomon sets were not enumerated. The project does not establish a superior dimension-reduction algorithm. A gain over a weak or planted baseline is recorded and is not presented as a method. Tiffany Tang and the RashomonDR authors have not contributed to this repository.
