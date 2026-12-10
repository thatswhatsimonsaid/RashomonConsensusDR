# Checkpoint 14 — Rashomon-derived geometric reliability

8 December 2026 (America/Los_Angeles). One hundred ten new fits on five independent S-curve draws. No consensus fit. Checkpoints 1–13 and the diversity summary are unchanged.

**Decision: REFORMULATE.** Near-optimal multiplicity, in the pools this pilot could actually train, does not supply a pairwise reliability ranking that is unavailable from the unrestricted ensemble. A ranking that does track latent neighborhood membership exists for unbiased copies of the latent coordinates. That ranking is ordinary ensemble dispersion of squared distance. A loss band is not part of the condition that makes it work, and the trained 5% bands either keep every embedding or drop initializations without improving the ranking.

Each result below is marked as a derivation, a unit-test calculation, a pilot calculation, or an interpretation.

## 1. Executive summary

The central question is whether near-optimal model multiplicity provides information about pairwise geometric reliability that is unavailable from an unrestricted embedding ensemble, and whether that information can improve multi-view dimension reduction.

On this pilot the answer is no for the second half, and no for the first half inside the trained pools. The diagnostic gate was frozen before the fits. A statistic passes only at ε = 0.05, only inside a same-objective pool of six embeddings, only if the band keeps at most 95% of that pool, and only if its average precision for latent 15-nearest neighbors beats three comparisons at once: the negative high-dimensional distance by 0.05, the trustworthiness-selected embedding by 0.05, and the same statistic on the unrestricted pool by 0.02. Four of five exploratory replications are required. No statistic recorded a single pass. Confirmation seeds were not fit. CoMDS was not fit.

Two trained families were eligible. Six neighbor-stress restarts of one fixed objective have relative loss spans 0.019–0.030, so ε = 0.05 keeps 6 of 6 embeddings in all five datasets. The restricted score and the unrestricted score are the same number. Six t-SNE random initializations have relative KL spans 0.103–0.270, and ε = 0.05 keeps 1, 4, 4, 2, and 4 of the six. Where Sun's Section 5 score is defined, its average precision is 0.666, 0.718, and 0.688, against observation-distance average precisions 0.693, 0.739, and 0.690 on those same draws. The gain over the unrestricted t-SNE pool is at most 0.007.

The mechanism that does predict latent neighbors is visible in the planted controls, which are not trained dimension-reduction fits. Independent isotropic copies of the latent coordinates give neighborhood-frequency average precision 0.991 and squared-distance-variance average precision 0.791, against a positive rate of 0.327 and an observation-distance average precision of 0.708. Distance variance, median absolute deviation, and interquartile range sit at 0.33. Six copies of one collapsed axis sit between 0.32 and 0.42 on every score. Low variance is then high confidence in the wrong geometry.

## 2. Prior-work and implementation audit

This is an interpretation of the committed reports and of the membership code. It is not a re-fit of Checkpoints 1–13.

**The old consensus attempt.** Checkpoints 6, 8, and 9 already compared a within-method loss band with unrestricted CoMDS. On the Checkpoint 6 Swiss roll the 5% band scores 0.753 and unrestricted CoMDS scores 0.750. On the Checkpoint 8 pools the native-loss span is at most 0.022 and the band keeps every embedding, so the two consensus fits are one fit. Checkpoint 9's within-config ε = 0.05 retention averages 0.986 across 144 groups. The diversity summary records the same pattern: geometric disagreement among embeddings is real, and it does not split into complementary latent directions. Trustworthiness selects t-SNE in all six S-curve and Swiss-roll replications, with height-triplet accuracy about 0.54–0.60, while the arc is recovered. Eight of nine stored full-pool CoMDS comparisons lose to that trustworthiness-selected embedding on the balanced triplet. The planted square in Checkpoint 4 is the control where specialist views and CoMDS beat the best view. Those views were built from different latent directions. They were not a loss band around one objective.

**Inactive 5% filter.** Checkpoint 11's 25 parametric UMAP restarts at σ = 0 keep a mean of 24.6 embeddings at ε = 0.05. The mean reference-loss standard error there is about 0.00115, and the ε = 0.005 absolute tolerance is about 0.00107, so bands thinner than that standard error are inside the scoring noise. Checkpoint 14's neighbor-stress pools repeat the inactive-filter finding with a different objective. The t-SNE pools are the first eligible family in this pilot whose span exceeds 5%. Dropping the high-KL initializations still does not beat the observation graph.

**Shared geometric distortion.** Checkpoint 12's shared-collapse regime, and Checkpoint 13's reading of it, already say that agreement among embeddings certifies the geometry they share. If that geometry drops an intrinsic direction, the certified graph is the wrong graph. Checkpoint 12 stopped because neighborhood frequency at σ = 0 had precision 0.630 against an observation 15-nearest-neighbor precision of 0.649, and at σ = 0.40 the two graphs overlapped by 0.80 while latent precision fell to 0.347. This checkpoint repeats the shared-distortion control on new draws and adds dispersion scores. They do not recover the latent neighbors either.

**Weak complementarity.** Checkpoint 9's between-algorithm pointwise 15-neighborhood Jaccard on the S-curve is about 0.55, and every nonlinear method's height-triplet median is about 0.53–0.55. Disagreement is not a split of the two axes. Checkpoint 4 is the construction in which the split is planted and consensus helps. Checkpoint 12 already showed that a unanimity rule deletes complementary edges. Section 7 below measures that deletion directly.

**Pair weights that already exist.** An and Tang's CoMDS stress accepts a pair-weight matrix, `weightmat`, in the vendored `smacofIndDiff`. The bridge copies one matrix onto every view. Checkpoint 1 already passed a k-nearest-neighbor frequency matrix into that slot, and Checkpoint 2 records that it hurt Iris. LoCoMDS does not take `weightmat`. Its weights are the short pairs inside each view. Checkpoint 6's `graph_rashomon_comds` weights views by overlap with a typical member and then calls uniform CoMDS. That is not Definition 3.2, and it is not a pair reliability weight. None of these was refit here.

**Sun's three scores.** Definition 3.1 is an additive gap around one dimension-reduction loss. This repository's membership rule is multiplicative and is applied only to the candidates that were trained. Definition 3.2 is a set of embeddings whose weighted high-dimensional adjacency matrices are close. It is not a set of edges. Section 5 then defines a pairwise score Ψ. The formula in the section uses the test embedding's distance against a median of the calibration distances: \(d + \lambda\sigma\) when the test distance is at most that median, and \(m + \lambda\sigma\) otherwise. Appendix B Algorithm 2 branches on whether the calibration mean is below the mean of the calibration means, and then adds \(d + \lambda\sigma\) or \(m + \lambda\sigma\). The published `mean_score_edges` implementation, already in `redr/redr/common_knowledge.py`, uses raw distances, a scaled median absolute deviation, and a min-max normalized median-or-max term. It has no calibration split and no λ. Checkpoint 14 implements all three and scores them separately. Neighborhood frequency is not substituted for any of them. On the trained t-SNE pools the Section 5 score and the Appendix B score differ by a mean absolute average precision of 0.006. On the planted complementary control they differ by 0.45. The formulas are different objects. They happen to agree when every embedding sees a similar geometry.

**Stored embeddings.** The Checkpoint 9 and Checkpoint 11 `.npy` files are gitignored and are absent from a fresh clone. The Checkpoint 2 S-curve arrays are committed and were used for the diversity-summary gallery. They are one dataset and a mixture of objectives. This pilot does not reuse them as replications. The new embeddings are written to `results/checkpoint14/reliability/embeddings.npz`, which the repository gitignore excludes together with other embedding arrays. The tables and figures are the committed record.

## 3. Precise research hypotheses

The empirical Rashomon set of one objective is the finite list

\[
\widehat{\mathcal R}_\epsilon
=
\{Z_m : L_m \le L_{\min} + \epsilon \max(|L_{\min}|, 10^{-8})\}.
\]

It is the output of `membership_mask`. It is not a uniform sample from a continuous Rashomon set. Losses from different objectives are not placed in one list.

For each retained embedding, pairwise Euclidean distances are computed after centering and dividing by the root-mean-square of the centered row norms. Neighborhood indicators do not use that normalization. The published-code score uses raw coordinates, matching `mean_score_edges`.

Three targets are distinguished and are not used as substitutes:

1. Membership in the latent 15-nearest-neighbor graph of the balanced intrinsic coordinates. The gate scores this target by average precision on a fixed candidate list.
2. Accuracy of a pairwise distance. The pilot reports the Spearman correlation between a dispersion and the absolute residual of a one-scale fit to the latent distance. That correlation is descriptive. It is not the gate.
3. Stability of a relationship across the retained embeddings. Stability is the input of the scores. It is not itself a claim that the relationship is latent-correct.

Latent coordinates are used only to compute the labels and the distance residuals. They do not choose the statistic, the candidate edges, ε, or the optimizer settings.

The frozen gate, in `redr/redr/reliability.py` and `experiments/study17_reliability/config.yaml`, is:

- H1. At ε = 0.05, some eligible statistic has average precision at least 0.05 above the negative ambient Euclidean distance and at least 0.05 above the negative distances of the embedding with the highest trustworthiness at k = 10.
- H2. That same restricted score is at least 0.02 above the identical statistic computed on the unrestricted family, and the retained fraction is at most 0.95.
- H3. H1 and H2 hold on at least 4 of the 5 exploratory dataset seeds 14000–14004. Eligible families are `tsne` and `stress_penalty_0` only. A pass would then be rechecked on seeds 14010–14012 before any consensus fit.

Average precision is undefined when the score does not vary or when the embedding list is too short to compute it. An undefined score fails the gate.

A separate statement was locked by the unit tests before the pilot, and it is not a gate: under isotropic perturbations of a fixed configuration, the variance of squared distance increases with latent length and the variance of distance does not. The decision rule uses that statement only when H1–H3 fail. The rule then says REFORMULATE. It says STOP THIS HYPOTHESIS only if an exploratory pass is later rejected by the confirmation split. ADVANCE requires the confirmation split as well. The confirmation split was not reached.

## 4. Candidate-generation protocol

The manifold is the repository S-curve generator, n = 150, noise 0.05, one dataset per seed. The trainer sees the standardized ambient coordinates. Five exploratory seeds produce 22 fits each, 110 fits in total. The budget was 150. The wall clock of the runner was 102 seconds. Summed fit time was 7.1 seconds. t-SNE trustworthiness at k = 10 is 0.979–0.995, so these are finished embeddings. An earlier timing attempt with `max_iter` 250 returned a non-finite KL; the frozen setting is `max_iter` 300.

| Family | Fits per dataset | What is held fixed | Relative loss span, mean (min, max) | Mean trustworthiness |
| --- | --- | --- | --- | --- |
| t-SNE, perplexity 15, random init, Barnes–Hut | 6 | objective, perplexity | 0.199 (0.103, 0.270) | 0.989 |
| Neighbor stress, k = 15, penalty 0 | 6 | objective, neighbor graph, repulsion sample | 0.023 (0.019, 0.030) | 0.939 |
| Neighbor stress, penalty 0.1, 1, or 5 | 2 each | that penalty | 0.010, 0.028, 0.020 | 0.922, 0.895, 0.891 |
| Neighbor stress, k = 8 or 30, penalty 0 | 2 each | that k | 0.018, 0.0005 | 0.967, 0.895 |

The neighbor-stress objective attracts each point toward its ambient k nearest neighbors, repels 12 fixed non-neighbors, and optionally adds Sun's PCA-alignment penalty \((1 - \cos)^2\) on those non-neighbors. Membership uses the attractive-plus-repulsive loss only. A different penalty is a different objective. A different k is a different objective. Those losses are never pooled. The penalty and k sweeps are descriptive. They are too small, and their losses are not comparable, so they cannot pass the gate.

The gap from the best loss to the second-best loss, as a fraction of the best loss, averages 0.020 for t-SNE (range 0.004–0.053) and 0.004 for penalty-0 stress (range 0.001–0.009). t-SNE's KL is a deterministic function of `random_state` on a fixed dataset, so the reference loss has no resampling standard error. Bands thinner than the second-best gap keep only the winning initialization. ε ≤ 0.01 does that for t-SNE on these draws. ε = 0.05 is above the second-best gap on four of the five t-SNE datasets and below it on seed 14000, which keeps one embedding.

ε = 0.05 keeps every penalty-0 stress embedding. The PCA penalties move the loss and lower trustworthiness, and within each penalty the two initializations usually still lie inside 5% of each other. Penalty 1 is the exception: its relative span reaches 0.062, and the mean retained fraction at ε = 0.05 is 0.90. That family has two embeddings. It was not eligible. Changing k changes the loss scale itself, from about 4.5 at k = 8 to about 7.5 at k = 15 to about 10.9 at k = 30. Pooling those losses would manufacture a band out of incompatible objectives. Within k = 30 the relative span is at most 0.001.

The useful finding is the one the protocol asked for. Realistic restarts of the neighbor-stress objective do not give the 5% band anything to drop. t-SNE random initializations do. Discarding the worse KL values does not improve latent-neighbor ranking. No deliberately poor embeddings were added.

## 5. Reliability-statistic definitions

Candidate edges are the directed 40-nearest neighbors of the standardized observations. There are 6,000 directed edges. The positive rate, the fraction that are also latent 15-nearest neighbors, is 0.315–0.332 across the five draws. Average precision at that rate is the prevalence baseline. A constant score returns NaN rather than the prevalence.

All of the following are functions of embeddings and of those edges. Higher values are treated as more reliable when average precision is computed, so dispersion and Ψ are negated.

**A. Neighborhood frequency.** \(s_{ij}\) is the fraction of embeddings in which j is among the 15 nearest neighbors of i. This is `directed_support` from Checkpoint 12. It is a baseline.

**B. Distance variance.** Sample variance, with one degree of freedom, of the RMS-normalized Euclidean distance. The derivation in Section 10 says this variance does not rank latent length under isotropic noise.

**C. Robust dispersion.** Unscaled median absolute deviation, and the interquartile range, of the same normalized distance.

**D. Squared-distance variance.** Sample variance of the squared RMS-normalized distance. This is a different functional from B. It is included because the derivation says it tracks length when the copies are unbiased. It is not one of Sun's scores.

**E. Equation 5.** Embeddings in insertion order are split in half. The first half, at least two embeddings, is the calibration set. The rest, at least one, is the test set. σ and the maximum are calibration quantities. The branch compares each test distance with the median of all calibration distances. The reported score is the mean of \(d + \lambda\sigma\) or \(m + \lambda\sigma\) over the test embeddings, with λ = 1. Lists shorter than three embeddings leave the score undefined.

**F. Appendix B.** The same split and the same λ. The branch is constant across test embeddings: it follows whether the calibration mean distance is below the mean of the calibration means.

**G. Published code.** Robust standard deviation \(1.4826 \times \mathrm{MAD}\), plus the median if the median exceeds the global median and the maximum otherwise. Both terms are min-max normalized and added. Lowest scores are the ones the published selector keeps. A unit test checks that the per-point truncation of this score matches `mean_score_edges`.

View-specific frequency is G computed inside one planted view. It is reported for the complementary control only. The trained families are already single-method pools, so their scores are view-specific by construction. No unanimity across t-SNE and neighbor stress is required, and their losses are not combined.

## 6. Diagnostic experiment results

The table is the mean average precision at ε = 0.05. A mean skips undefined scores. The count is the number of seeds with a defined score. Observation average precision is 0.708 on the stress rows, where all five seeds contribute, and the same 0.708 when averaged over the t-SNE seeds. The trust-selected t-SNE embedding scores 0.705. The trust-selected stress embedding scores 0.550. Positive rate is 0.327.

| Family | Statistic | Defined | Restricted AP | Unrestricted AP | Minus observation | Minus selected | Minus unrestricted | Retained fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stress, penalty 0 | Equation 5 | 5/5 | 0.605 | 0.605 | −0.103 | +0.055 | 0 | 1.00 |
| stress, penalty 0 | Appendix B | 5/5 | 0.604 | 0.604 | −0.104 | +0.054 | 0 | 1.00 |
| stress, penalty 0 | Published code | 5/5 | 0.596 | 0.596 | −0.113 | +0.045 | 0 | 1.00 |
| stress, penalty 0 | − squared-distance variance | 5/5 | 0.553 | 0.553 | −0.155 | +0.003 | 0 | 1.00 |
| stress, penalty 0 | Neighborhood frequency | 5/5 | 0.512 | 0.512 | −0.196 | −0.038 | 0 | 1.00 |
| stress, penalty 0 | − distance variance | 5/5 | 0.436 | 0.436 | −0.272 | −0.114 | 0 | 1.00 |
| stress, penalty 0 | − IQR | 5/5 | 0.409 | 0.409 | −0.300 | −0.141 | 0 | 1.00 |
| stress, penalty 0 | − MAD | 5/5 | 0.407 | 0.407 | −0.302 | −0.143 | 0 | 1.00 |
| t-SNE | Equation 5 | 3/5 | 0.691 | 0.690 | −0.016 | −0.006 | +0.005 | 0.50 |
| t-SNE | Appendix B | 3/5 | 0.690 | 0.684 | −0.017 | −0.007 | +0.009 | 0.50 |
| t-SNE | Published code | 4/5 | 0.687 | 0.672 | −0.019 | −0.011 | +0.019 | 0.50 |
| t-SNE | − squared-distance variance | 4/5 | 0.653 | 0.652 | −0.053 | −0.045 | +0.006 | 0.50 |
| t-SNE | − distance variance | 4/5 | 0.595 | 0.616 | −0.111 | −0.103 | −0.014 | 0.50 |
| t-SNE | − IQR | 4/5 | 0.592 | 0.610 | −0.114 | −0.106 | −0.015 | 0.50 |
| t-SNE | − MAD | 4/5 | 0.573 | 0.613 | −0.133 | −0.125 | −0.040 | 0.50 |
| t-SNE | Neighborhood frequency | 4/5 | 0.564 | 0.593 | −0.142 | −0.134 | −0.022 | 0.50 |

Seed 14000 keeps one t-SNE embedding at ε = 0.05, so every t-SNE score is undefined there. Seed 14003 keeps two, so Equation 5 and Appendix B are undefined there and the dispersion scores are defined. The three defined Equation 5 values are 0.666, 0.718, and 0.688. Each is below the observation score on that seed. The largest gain over the unrestricted Equation 5 score is 0.007. The largest gain of any t-SNE statistic over its unrestricted version is 0.048, for the published-code score on one seed, and that seed still loses to the observation distance.

Equation 5 on the stress pool beats the trust-selected stress embedding in all five seeds (gains 0.004–0.131) and loses to the observation distance in all five (deficits 0.007–0.180). The retained fraction is 1, so H2 fails even on the comparison the score wins. The trust-selected stress embedding is a weak neighborhood ranker, at 0.550. Beating it is not the same as beating the ambient distance graph.

Spearman correlation of dispersion with scale-adjusted distance error, at ε = 0.05, is positive and small. For t-SNE, on the four seeds with at least two retained embeddings, distance-variance correlations are 0.053, 0.257, 0.150, and 0.258. Squared-distance-variance correlations are 0.088, 0.253, 0.188, and 0.284. For stress, the five distance-variance correlations are 0.157, 0.059, 0.015, 0.086, and 0.170. Larger cross-embedding dispersion lines up weakly with larger residual error. The association does not produce a neighbor ranking that beats the observation distances. Low variance is not a certificate of a correct edge. Section 10 says why that certificate would be the wrong direction under isotropic noise anyway.

The descriptive families, two initializations each, stay below the observation score. At ε = 0.05 their neighborhood-frequency average precisions are 0.410 (k = 30), 0.514 (k = 8), 0.502 (penalty 0.1), 0.496 (penalty 1), and 0.495 (penalty 5). Equation 5 is undefined because a pool of two cannot fill a calibration half and a test half. Their retained fractions are 1 except penalty 1, whose mean fraction is 0.90. Raising the PCA penalty lowers trustworthiness from 0.939 at penalty 0 to 0.891 at penalty 5. It does not create a reliability score that beats the ambient graph.

No eligible row, at any grid ε or any exact entry threshold, satisfies `restriction_helps`. That check was computed after the pilot and was not used to move the gate. It says the negative result is not an artifact of freezing ε = 0.05.

## 7. Negative controls

The controls use the same five datasets, the same candidate edges, and the same labels. The embeddings are planted. They are mechanism checks. They are not evidence that a trained method works. Means are over five seeds. Prevalence is 0.327. Observation-distance average precision is 0.708.

| Regime | Construction | Support | − Var(D) | − Var(D²) | Equation 5 | Appendix B | Published code |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Shared distortion | 6 copies of the arc axis, noise scale \(10^{-4}\) | 0.353 | 0.325 | 0.407 | 0.408 | 0.408 | 0.423 |
| Independent noise | 8 copies of the intrinsic coordinates, noise scale 0.05 | 0.991 | 0.334 | 0.791 | 0.864 | 0.864 | 0.699 |
| Complementary | 3 arc-axis copies and 3 height-axis copies, noise scale 0.02 | 0.443 | 0.668 | 0.778 | 0.424 | 0.873 | 0.787 |

Ranges are tight. Independent-noise support is 0.989–0.992. Independent-noise squared-distance variance is 0.770–0.815. Shared-distortion scores are 0.320–0.429. Every shared-distortion score loses to the observation graph by at least 0.28.

The three regimes separate the statistics.

Independent noise is the case the derivation describes. Neighborhood frequency is nearly perfect because each copy's 15-nearest neighbors are a noisy version of the truth. Distance variance, MAD, and IQR stay at the prevalence. Squared-distance variance ranks latent neighbors well and beats the observation graph on this planted list. Equation 5 and Appendix B also rank well here, because the test distance itself carries the latent length and the two branch rules agree. The published-code score, at 0.699, ties the observation graph and does not add a further gain. None of this uses a loss. There is no loss on a planted copy.

Shared distortion is the case in which every embedding reproduces one wrong map. Dispersion collapses, so a rule that trusts low variance trusts the collapsed axis. Neighborhood frequency agrees on the arc-neighbors and misses the pairs that differ in height. Sun's score, under either branch, certifies the geometry the set concentrates on. Theorem 5.1 in Sun et al. is a bound on the sign of a difference of expected scores inside the set being averaged. If the set is this set, the bound can certify the wrong pair. The control is the numerical version of that remark: every stability score has average precision near 0.33–0.42.

Complementary views are the case Checkpoint 4 used for consensus, measured here as a reliability-ranking problem. Pooled neighborhood frequency falls to 0.443. Frequency inside the arc views alone is 0.358 (range 0.338–0.369). Frequency inside the height views alone is 0.425 (range 0.404–0.439). A relationship that is stable inside the view that preserves one axis is not a latent neighbor in the plane, and requiring both views to agree deletes the pairs that only one axis can see. Squared-distance variance on the pooled complementary list still ranks latent neighbors, at 0.778, because a pair that is far on exactly one axis has a large distance in one view and a small distance in the other. Equation 5 falls to 0.424 on this list. Appendix B stays at 0.873. The test-distance branch and the calibration-mean branch are not interchangeable once the views preserve different axes. The published-code score stays high, at 0.787, and is a third object again.

The trained pools look like neither the independent-noise column nor the complementary column. Their Equation 5 scores sit near 0.60–0.69, their distance-variance scores sit well below the observation graph, and their Equation 5 and Appendix B scores agree. That is the signature of embeddings that share a geometry and add a modest amount of initialization noise, which is the Checkpoint 9 description of trained S-curve embeddings.

## 8. Epsilon dependence

The grid is \(0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, \infty\). Exact entry thresholds are in `epsilon_metrics.csv` with `on_grid` false. Membership changes only at those thresholds. The figure `results/checkpoint14/reliability/epsilon_precision.pdf` plots grid values. A point is the mean of the seeds whose score is defined. At small ε most scores are undefined, so the curves start where at least one seed has two embeddings, or three for Equation 5.

Neighbor stress, penalty 0, keeps 1.0, 1.0, 1.8, 3.4, 5.4, and then 6.0 embeddings at the grid points from 0 through 0.05. Equation 5 is undefined through ε = 0.005, defined on 2 of 5 seeds at ε = 0.01 (mean 0.555), and defined on 5 of 5 seeds from ε = 0.02 onward (mean 0.604, then 0.605). From there through ∞ the score does not move, because the band has already kept the whole family. Mean Procrustes distance on the full family is 0.168 (range 0.050–0.301). The embeddings are not identical. Their losses are still inside 3%.

t-SNE keeps 1.0, 1.0, 1.2, 1.2, 2.0, 3.0, 4.6, 5.8, and 6.0 embeddings across the same grid. Equation 5 first has a five-seed story at ε = 0.05, and only on three seeds. Its mean is 0.691 at ε = 0.05, 0.695 at ε = 0.10, 0.691 at ε = 0.25, and 0.690 at ∞. The curve is flat once the score exists. It stays below the observation line at 0.708 and below or on the trust-selected line at 0.705. Mean Procrustes distance among the embeddings retained at ε = 0.05 is 0.201 on the seeds that keep at least two (range 0.133–0.267). At ∞ it is 0.262. Geometric diversity is present. It does not translate into a better neighbor ranking as ε grows, and it does not translate into one as ε shrinks.

Seed 14000's t-SNE entry thresholds are 0, 0.053, 0.054, 0.063, 0.088, and 0.103. The conventional point ε = 0.05 falls between the first and second entry and keeps one embedding. The exact threshold that admits the second embedding does not create a score that passes the margins either. No entry threshold on any eligible family does.

The response is not unimodal, and there is no intermediate ε at which the restricted score pulls away from the unrestricted score by 0.02 while also beating the observation graph. Differences of a few thousandths between ε = 0.05 and ∞ are smaller than the second-best KL gap, which averages 0.020. They are not a selected operating point.

## 9. Consensus comparisons

Phase 5 was not run. The diagnostic gate is the condition for fitting a reliability-weighted stress, and no statistic passed it. Unrestricted CoMDS, LoCoMDS, Sun's graph-refinement refit, frequency-weighted CoMDS, and variance-weighted CoMDS were not called. Fitting them after a failed gate would be a search for a positive consensus result on scores that do not rank the target.

The comparisons that were run are the ones the gate uses: the observation distance, one trustworthiness-selected embedding, and the same score on the unrestricted family. On t-SNE, the trustworthiness-selected embedding already matches the observation graph (0.705 against 0.708). The ensemble scores do not improve on that pair. On neighbor stress, the selected embedding is weaker than the observation graph, and the ensemble scores that beat the selected embedding are identical to the unrestricted ensemble because the band is empty of exclusions.

## 10. Theoretical findings and counterexamples

**Derivation. Distance variance and squared-distance variance.** Let \(Z = Y + E\) with \(E\) isotropic, coordinatewise variance \(\sigma^2\), and let \(a = Y_i - Y_j\), \(N = E_i - E_j\). The squared distance is \(\|a\|^2 + 2 a^\top N + \|N\|^2\). If the noise is Gaussian and independent of \(a\), the cross term has mean zero and variance proportional to \(\sigma^2 \|a\|^2\), and

\[
\operatorname{Var}(\|Z_i - Z_j\|^2) = 8\sigma^2 \|a\|^2 + \operatorname{Var}(\|N\|^2).
\]

The variance of the squared distance increases with latent length. The Euclidean distance is \(\|a\| + u^\top N + O(\|N\|^2 / \|a\|)\) when \(\|a\|\) is large relative to \(\sigma\), with \(u\) the unit vector along \(a\). The leading noise term has variance that does not depend on \(\|a\|\). Sample variance of distance is then a poor ranker of latent length. Sample variance of squared distance is a ranker of latent length. The derivation assumes the copies are perturbations of the true coordinates. A loss threshold does not appear.

**Unit-test calculation.** Thirty isotropic copies at noise scale 0.05 give Spearman correlation above 0.85 between squared-distance variance and latent length, and absolute Spearman correlation below 0.25 for distance variance. Six near-copies of an arc-only embedding have maximum distance variance below \(10^{-10}\) and mean absolute upper-triangular distance error above 0.05 against the latent distances. The tests are `tests.test_reliability`.

**Pilot calculation.** The independent-noise control is the same calculation on the candidate-edge list rather than on all pairs: squared-distance variance has average precision 0.791 and distance variance has 0.334. The shared-distortion control is the counterexample: variance near zero, average precision near the prevalence, latent neighbors unrecovered. Both are in Section 7.

**What would make a Rashomon restriction help.** The sufficient condition above applies to every unbiased copy, inside or outside a loss band. A restriction improves the ranking only if the discarded embeddings are biased relative to the retained ones and the score is sensitive to that bias. The neighbor-stress family discards nobody at ε = 0.05. The t-SNE family discards high-KL initializations. The change in average precision is at most a few hundredths and goes the wrong way for several dispersion scores. This pilot does not contain the bias pattern the condition requires.

**Shared-bias counterexample, as a statement about Sun's theorem.** If every embedding in the calibration and test lists omits the same direction, Ψ concentrates on the distances those embeddings share. A high score is then evidence about the set, not evidence about the latent graph. The shared-distortion row is that case for Equation 5, Appendix B, the published code, neighborhood frequency, and both variances. Checkpoint 13's ambiguity identity is the matching statement for distance averaging: the ensemble error equals the mean member error minus disagreement, and disagreement is zero when the members share a bias. Neither identity is a consistency theorem for CoMDS. CoMDS is an INDSCAL stress. Distance averaging is a different estimator. This checkpoint does not claim that a weight matrix built from Ψ or from a variance makes that stress consistent.

**Conjecture, labeled as such.** On trained S-curve embeddings the dominant error is shared. Initialization noise adds a small, roughly unbiased component. Dispersion scores then measure the small component and stay weak as latent-neighbor rankers, while the ambient neighbor graph, which sees the height coordinate directly in the three-dimensional sample, remains the stronger ranker of the latent 15-nearest neighbors. The pilot is consistent with this conjecture. Five datasets do not prove it.

## 11. Novelty assessment

No new consensus objective was defined or fit.

Neighborhood frequency as a CoMDS pair weight is the Checkpoint 1 input to An and Tang's existing `weightmat`. Checkpoint 12 already measured it as a predictor of latent neighbors and stopped. Using it again would be that baseline with a new table.

Sun, Huang, Parikh, and Rudin extract a common-neighborhood graph inside one method and refit that method. They do not pass Ψ to CoMDS. Implementing Equation 5, Appendix B, and the published code side by side is an audit of their score, not a new score. The audit's empirical content is that the first two agree on these trained pools and disagree on planted complementary views.

Variance-weighted stress would be Carroll and Chang's pair-weighted INDSCAL model, or Bai, Wang, Long, and Hu's weighted multi-view MDS, with a dispersion statistic in the weight slot. Viswanath and Madabhushi's consensus embeddings and the Procrustes ensembles cited in `research/NOVELTY.md` already aggregate repeated embeddings. A weight equal to an inverse variance is a known scheme. The pilot says the scheme does not have a useful input on these pools: distance variance does not rank latent neighbors even in the favorable planted model, and squared-distance variance ranks them in that model without any reference to a loss band.

The project-specific result is the negative gate. Near-optimal t-SNE and neighbor-stress multiplicity does not beat the observation distances or a trustworthiness-selected embedding at predicting latent neighbors, and the loss band does not improve the ensemble score.

## 12. Recommended next step

Do not open a confirmatory consensus experiment on these statistics. The confirmation seeds stay unused. The fit budget was not extended.

A later claim that a Rashomon set improves pairwise reliability needs a candidate pool the loss band actually shrinks, a discarded set that is biased rather than merely higher-loss, and a score that then beats the ambient neighbor graph on dataset replications that were not used to choose the score. The 110 fits in this pilot did not produce that pool. Generating worse embeddings in order to populate the outside of the band would answer a different question.

The piece worth keeping is the split between the targets and between the scores. Neighborhood membership, distance error, and cross-embedding stability moved differently in the three planted regimes. Equation 5, Appendix B, and the published implementation moved differently in the complementary regime. Any later weight matrix should name which of those objects it is using.

**REFORMULATE.**
