# Checkpoint 10 — When does consensus help?

Diagnostic reanalysis, 1 December 2026 (America/Los_Angeles). No new embeddings were fit. No epsilon sweep was repeated. No candidate pool was enlarged. Checkpoints 3 through 9 are unchanged.

**Recommendation: no-go.** Do not run another simulation campaign, and do not add a diagnostic selector. The stored pools already say when consensus beats the embedding a practitioner can select, and the observables that would drive a selector do not separate those cases.

## What was already known

An and Tang propose CoMDS to replace the choice of a dimension-reduction method with the geometry that is shared across methods. Their own limitations section says the squared objective follows outliers, and that t-SNE and UMAP make long distances meaningless. LoCoMDS is their answer to those two problems. In their benchmarks, LoCoMDS stays stable when a poor method such as HLLE is added to two good ones. They compare consensus with the input methods and with Meta-Spec and Multi-SNE. They do not give a test, computable before the consensus is fit, for the case where the shared geometry is the wrong geometry.

The selection problem they start from is older. Venna and Kaski’s trustworthiness ranks embeddings by how well low-dimensional neighborhoods match the observation space. Espadoto, Martins, Kerren, and Telea show on a large suite that no method wins every dataset and every metric. Nylund, Correll, and Padilla find that the median of repeated UMAP runs matches a single run on standard quality metrics, and that perturbing the inputs trades local quality for global quality. None of these results says that disagreement among embeddings is evidence those embeddings carry different recoverable information.

Checkpoints 4 and 7 planted that missing case. Views built from different latent directions, with between-view neighborhood overlap of 0.06 to 0.18, give CoMDS a balanced-triplet gain of 0.12 to 0.17 over the single view chosen by structural loss. Checkpoints 6, 8, and 9 then trained real algorithms. Those pools disagree, the Rashomon band stays almost inactive, and consensus loses to the best single embedding. This checkpoint asks whether anything already measured on those pools predicts which of the two outcomes will occur.

## What was compared

Every stored pool was scored the same way. The reference embedding is the one an unsupervised rule would return: minimum structural loss in Checkpoint 4, minimum selection score in Checkpoint 7, and maximum trustworthiness in Checkpoints 6, 8, and 9. The consensus is uniform CoMDS of the full pool. The outcome is the difference in balanced intrinsic triplet accuracy. Trustworthiness, label purity, and the height triplet are reported beside it. Latent coordinates stay outcomes. They are not used to choose the reference embedding.

The candidate observables are within- and between-configuration neighborhood overlap, local and global distance disagreement, the trustworthiness gap, the fraction of embeddings within 0.02 of the best trustworthiness, and the widest within-configuration native-loss span. The script is `redr/scripts/analyze_consensus_diagnostic.py`. It only reads the saved tables.

## Trained pools: consensus loses to the selectable embedding

Ten trained comparisons have a balanced triplet. Full CoMDS is worse than the trustworthiness-selected embedding in nine. The exception is the one-seed S-curve with ten nuisance coordinates, at +0.009, while trustworthiness of that consensus falls by 0.122.

| Pool | Full CoMDS minus best | Quality-weighted minus best | LoCoMDS minus best | Trust gap | Between overlap | Widest loss span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Checkpoint 6 Swiss roll | −0.042 | −0.041 | −0.057 | — | — | — |
| Checkpoint 8 S-curve | −0.016 | — | −0.026 | 0.021 | 0.670 | 0.022 |
| Checkpoint 8 Swiss roll | −0.016 | — | −0.010 | 0.017 | 0.523 | 0.014 |
| S-curve 5100 | −0.038 | −0.021 | −0.030 | 0.131 | 0.575 | 0.028 |
| S-curve 5101 | −0.083 | −0.060 | −0.110 | 0.118 | 0.585 | 0.119 |
| S-curve 5102 | −0.011 | −0.001 | −0.025 | 0.129 | 0.542 | 0.075 |
| Swiss 5200 | −0.008 | −0.010 | −0.009 | 0.123 | 0.495 | 0.069 |
| Swiss 5201 | −0.015 | −0.015 | −0.012 | 0.124 | 0.537 | 0.065 |
| Swiss 5202 | −0.022 | −0.016 | −0.018 | 0.118 | 0.520 | 0.068 |
| S-curve plus nuisance | +0.009 | 0.000 | 0.000 | 0.190 | 0.210 | 0.000 |

Quality weights beat the selected embedding in 0 of 8 comparisons. LoCoMDS beats it in 0 of 10. On digits, where there is no latent triplet, full CoMDS loses 0.044, 0.083, and 0.055 trustworthiness and about 0.08 label purity. The Checkpoint 6 Gaussian mixture is omitted from the table: every strong method already has adjusted Rand 1, so consensus cannot improve the cluster recovery that study measured.

The trustworthiness gap and the loss span do not mark a pool where averaging helps. Checkpoint 8’s primary pools have trust gaps of 0.02 and loss spans of 0.02, and consensus still loses 0.016. Checkpoint 9’s heterogeneous pools have trust gaps near 0.12, and the loss is larger, not smaller. On the S-curve, 58% to 73% of the embeddings sit within 0.02 trustworthiness of the best. Dropping the tail is not the remedy. The near-best majority is already worse as an average than its best member.

Local and global disagreement move together. The nuisance pool is high on both (global 0.32, local 0.30) because every method loses the arc. The clean S-curve pool with the largest global disagreement, seed 5101 at 0.36, is the pool where consensus loses the most (−0.083). There is no scale at which disagreement predicts a gain.

The oracle gap says the same thing from the other side. In several replications the pool contains an embedding whose balanced triplet beats the trustworthiness-selected one, by 0.015 to 0.118. Full CoMDS does not move toward that embedding. It moves away from the selected one. Height triplets of the consensus are lower than the selected embedding’s height on every clean replication. Aggregation does not collect the short axis that individual methods miss.

<img src="../results/checkpoint10/diagnostic/trained_disagreement.png" alt="On trained pools, full CoMDS is below the trustworthiness-selected embedding except for a nuisance run whose gain is 0.009." />

Each point is one stored trained replication from Checkpoints 6, 8, and 9. The vertical axis is full CoMDS minus the maximum-trustworthiness embedding, balanced intrinsic triplet accuracy. The nuisance S-curve is the only positive point, +0.009. No error bars. This figure rereads earlier studies. It is not a new sample.

## Planted pools: the same observables have both signs

Checkpoint 4 is the setting where consensus is useful. Uniform CoMDS of every view beats the minimum-structural-loss view by 0.165, 0.123, 0.019, and 0.172 balanced triplet on the long square, the square, the hidden square, and the stretched square. LoCoMDS is at least as high. Trustworthiness moves the other way, by −0.031 to −0.093. The best single view is the most faithful to ambient neighborhoods and the worst at the missing direction. Between-view neighborhood overlap in those four conditions is 0.065, 0.069, 0.059, and 0.175. Every trained pool except the nuisance collapse has between-configuration overlap of at least 0.40.

That separation describes these studies. It is not a selector. The hidden square has the lowest overlap and the smallest gain. The nuisance pool, at overlap 0.21, sits between the planted views and the trained views and does not produce a usable gain. A threshold drawn between 0.18 and 0.40 would be drawn on the same points it claims to classify.

Checkpoint 7 makes the stronger point, because disagreement was measured inside a factorial rather than confounded with the data source. With an informative score, mean pairwise disagreement does not order the consensus-minus-best difference. High-quality identical copies disagree by 0.14 and consensus gains 0.053. High-quality complementary copies disagree by 0.40 and gain 0.048. Severe complementary copies disagree by 0.64 and lose 0.009. Severe harmful copies disagree by 0.58 and lose 0.064. Shared complementary copies gain 0.077 at disagreement 0.42, and shared harmful copies lose 0.067 at disagreement 0.43.

The quality level sorts the sign more cleanly than the diversity label. High-quality cells all gain. Severe cells lose or tie. Complementary is not sufficient, and identical is not necessary. The gain on identical copies is the average of noisy draws of one geometry. Trained seeds are not those draws. Their native spans are a few percent, so the best seed is already as good as their average.

<img src="../results/checkpoint10/diagnostic/planted_disagreement.png" alt="In the planted factorial, consensus-minus-best is positive for high-quality cells and negative for severe cells at the same disagreement." />

Checkpoint 7 planted squares, n = 80, informative selection score. Each point is one quality-by-diversity cell, the mean of four replications. Color is the planted quality level. The vertical axis is consensus minus the score-selected embedding, balanced intrinsic triplet. The points are means. They are not confidence intervals.

When the Checkpoint 7 score is misleading or null, consensus beats the score-selected embedding by 0.3 to 0.4. That happens because the score selected a bad embedding. It is not evidence against trustworthiness selection, and it is not a reason to prefer consensus once a criterion that tracks fidelity is available. Gibbs weights that use the same misleading score fall with it.

## Why a diagnostic was not built

A selector would have to tell complementary disagreement from distorted disagreement using only the observables above. In the trained pools those observables never coincide with a consensus gain. In the planted factorial the same disagreement occurs with both signs, and the sign follows the quality of the draws, which trustworthiness already measures directly. Selecting the maximum-trustworthiness embedding is the rule those measurements support. Consensus, quality weights, LoCoMDS, and the Rashomon band are the alternatives it beats on the trained data.

Fitting a threshold or a small classifier to fourteen trained replications and twenty planted cells would report the separation already visible here. It would not be evidence that the rule travels. No such model was fit.

## What the negative results characterize

Consensus dimension reduction, as implemented by CoMDS and LoCoMDS on these pools, fails relative to a competent single embedding in three recurring situations.

1. The members are converged seeds or near-best configurations of real algorithms. They share local neighborhoods. Their average is a blur of layouts that are already good, and the best one of them is better than the blur.
2. The members disagree because some configurations give up a direction the others keep, or because all of them miss the same direction. The shared part of the fit is the shared error. Trustworthiness ranks the locally faithful views above the view that keeps more of a weak axis, and the consensus follows the majority.
3. A within-method loss band is inactive or drops one seed. It cannot remove a configuration that is bad on a different objective, and it cannot remove an error that every near-best embedding shares.

Consensus beats the selected embedding in the stored record when the views were built to carry different latent directions, or when the selection score itself is noise. Neither of those is detected by loss variation, redundancy, or the split between local and global disagreement.

## Recommendation

No further simulation of this question. Another manifold would re-estimate a negative that already has the same sign on the Checkpoint 6 Swiss roll, the Checkpoint 8 S-curve and Swiss roll, and six Checkpoint 9 replications. A new aggregator is not indicated. A 25-replication array is not indicated.

The open scientific problem is not the sample size. It is an unsupervised signal that a disagreement preserves information the best local embedding lacks. Trustworthiness, native-loss span, neighborhood overlap, and local-versus-global disagreement are not that signal in any pool this project has stored. Until a trained objective is known, before the consensus is fit, to preserve a direction the others lose, and until some unsupervised score ranks that objective above the locally faithful ones, there is nothing further for CoMDS to be asked to combine.
