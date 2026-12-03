# Checkpoint 13 — Theory-guided Rashomon consensus

2 December 2026 (America/Los_Angeles). No new dimension-reduction training. One deterministic call to the installed CoMDS solver on a 20-point grid. Checkpoints 1–12 are unchanged.

**Recommendation: STOP.** Aggregating near-optimal embeddings beats a single embedding when the members' errors bracket the target, or when the views are axis projections that an INDSCAL model can weight separately. A loss band improves on the unrestricted pool only when it drops members outside that set and the loss ranks them correctly. Exchangeable restarts of one objective do neither. The identities that give these conditions are classical. They do not identify a new selector, and they do not justify another ε grid.

Each result below is marked as a proof, an exact numerical calculation, a stored-embedding calculation, or an interpretation.

## 1. Executive summary

The finite pools in Checkpoints 8–12 sit in the shared-distortion case. Their loss span is inside a 5% relative band, so the band and the unrestricted pool are the same set. Their pairwise distances disagree by a modest amount. Averaging those distances reduces error relative to the average member and increases error relative to the best member. The missing latent direction is not a function of the embeddings, so no weight on those embeddings recovers it.

The case in which consensus beats every member is real and narrow. Two scalar estimates +1 and −1 average to the target 0. Two exact axis projections have INDSCAL stress 0 at the full configuration, and the installed solver recovers that configuration on a 5×4 grid (distance-rank correlation 0.992). The average of the two projected distance matrices is a different object: no single scale turns it into the Euclidean distances. CoMDS is this INDSCAL problem. It is not the average of the distance matrices.

A loss threshold is a third object. It helps when the discarded views are the ones whose errors do not cancel and the loss ranks those views as worse. It hurts when the loss ranks them as better. When every loss lies inside the tolerance, every larger tolerance returns the same ensemble. There is no universal optimal ε.

Whether the average beats the best member is not identifiable from the ensemble. The two numbers {+1, −1} beat the best member when the target is 0 and lose when the target is 1. Neighborhood overlap, Procrustes distance, trustworthiness, native loss, and neighborhood support are unchanged if the embeddings and the ambient sample are unchanged. They cannot certify that an agreed geometry is the latent geometry.

## 2. Audit of Checkpoints 1–12

This is an interpretation of the committed reports and of the membership code. It is not a re-fit.

**Finite pool and continuous set.** Sun, Huang, Parikh, and Rudin, Definition 3.1, is a set of parameters. `membership_mask` is a threshold on the candidates that were trained. Twenty-five seeds are twenty-five optimizer outputs on one sample. A count of those outputs is not the volume of the continuous set. The paired comparisons remain statements about the trained lists.

**Additive and multiplicative tolerances.** Definition 3.1 uses an absolute gap δ. Semenova, Rudin, and Parr use an absolute gap θ as well. The repository rule keeps a candidate when

\[
L \le L^\star + \varepsilon \max(|L^\star|, 10^{-8}).
\]

ε = 0 keeps ties within \(10^{-8}\). ε = ∞ keeps every finite loss. For a loss near 0.22, ε = 0.05 is an absolute gap of about 0.011. Within one study every rule uses this formula, so the paired signs do not depend on rewriting it as an additive δ. Across studies with different loss scales, the same ε is not the same absolute gap.

**Seeds and datasets.** Seeds of one fit share the sample \(X\). Their errors are dependent. The variance formula \(σ^2/M\) is the risk of an average of uncorrelated mean-zero errors. It is not the risk of 25 UMAP restarts. The algebraic decomposition in Section 4 holds either way. It does not require independence.

**Diversity and complementarity.** Procrustes distance and neighborhood overlap measure disagreement among embeddings. Complementarity, in the sense that makes the average better than every member, is disagreement that brackets the target. Checkpoint 9 records between-configuration neighborhood overlap 0.567 on the S-curve together with height-triplet accuracy between 0.53 and 0.61 for every nonlinear configuration. That is disagreement without a split of the two axes. Checkpoint 11 records the same pattern under observation noise: Procrustes distance rises and balanced triplet accuracy falls in all five replications.

**Uniform consensus and loss filtering.** On the Checkpoint 8 pools the native-loss span is at most 0.022, and the 5% band keeps every embedding. The Rashomon consensus and the unrestricted consensus are one fit. Reporting them as two tests would double-count. The reports identify the equality. The same band is selective on the planted Checkpoint 7 cells, where the losses were built to vary. Those cells are evidence about a filter with something to drop.

**Observation neighborhoods and the latent manifold.** Trustworthiness compares an embedding with the ambient sample. Balanced triplet accuracy compares it with the unfolded coordinates. Checkpoint 4 records a consensus that wins the balanced triplet and loses trustworthiness. Checkpoint 12 records high neighborhood support on the noisy observation graph, whose precision against the latent 15-nearest neighbors falls from 0.649 to 0.347 as the noise scale goes from 0 to 0.40. Agreement with \(X\) and recovery of the unfolding are different scores.

**What the audit does not overturn.** No calculation error turned up that reverses a paired sign in Checkpoints 3–12. Two readings would overstate those tables. The controlled ensembles in Checkpoint 3 are Procrustes means of planted coordinates, and the report says so. They are not CoMDS. The arc-length edge in Checkpoint 2 is an one-axis score. Checkpoint 3 replaced it with the balanced triplet for the replication endpoint. Later checkpoints use that endpoint.

**CoMDS, as implemented.** `fit_consensus.R` calls `coMDS` with `constraint = "indscal"`. Each view is a diagonal reweighting of one group configuration. `locoMDS` builds within-view local weights and does not take `weightmat`. The bridge already records that split. LoCoMDS is a different objective, not a reweighting of the same stress.

## 3. Model and assumptions

Let \(t \in \mathbb{R}^p\) be a target. In the scalar examples, \(p = 1\) and \(t\) is a pairwise distance error, with the target error equal to 0. In the embedding examples, \(t\) is the vector of upper-triangular latent distances after each distance vector has been divided by its own root-mean-square.

View \(m = 1, \ldots, M\) supplies \(y_m \in \mathbb{R}^p\),

\[
y_m = t + b_m + \xi_m.
\]

\(b_m\) is a systematic error. \(\xi_m\) is a random error. The equal-weight average is \(\bar y = M^{-1} \sum_m y_m\). Weights \(w_m \ge 0\) with \(\sum_m w_m = 1\) give \(\bar y_w = \sum_m w_m y_m\).

This average is an analytical model of aggregation. It becomes the minimizer of an identity-model stress only in the sense of Proposition 13. It is not the CoMDS estimator. CoMDS minimizes a weighted-Euclidean stress. For a group configuration \(G \in \mathbb{R}^{n \times r}\) and nonnegative axis weights \(c^{(m)} \in \mathbb{R}^r\),

\[
d_{ij}(G, c) = \Bigl( \sum_{a=1}^{r} c_a (G_{ia} - G_{ja})^2 \Bigr)^{1/2},
\]

\[
S(G, \{c^{(m)}\}) = \sum_{m=1}^{M} \sum_{i < j} \bigl( d_{ij}(G, c^{(m)}) - \delta_{ij}^{(m)} \bigr)^2.
\]

The installed solver normalizes stress and uses SMACOF. \(S\) is the population criterion used in the proofs. Assumptions used only in the variance propositions: the \(\xi_m\) are uncorrelated, \(E[\xi_m \mid b_m] = 0\), and \(\mathrm{Var}(\xi_m) = \sigma_m^2\) coordinatewise. The identity propositions do not use those assumptions.

The empirical Rashomon set of a finite list with losses \(L_m\) is

\[
R_\varepsilon = \{ m : L_m \le L^\star + \varepsilon \max(|L^\star|, 10^{-8}) \},
\]

where \(L^\star = \min_m L_m\), restricted to finite losses. This is the code, not Definition 3.1.

## 4. Propositions

### Proposition 1 (ambiguity identity). Proof.

For \(w_m \ge 0\), \(\sum_m w_m = 1\), and \(\bar y_w = \sum_m w_m y_m\),

\[
\|\bar y_w - t\|^2 = \sum_m w_m \|y_m - t\|^2 - \sum_m w_m \|y_m - \bar y_w\|^2.
\]

Expand \(y_m - t = (y_m - \bar y_w) + (\bar y_w - t)\). The cross term is \(2(\bar y_w - t)^\top \sum_m w_m (y_m - \bar y_w) = 0\).

This is the decomposition of Krogh and Vedelsby (NIPS 1995, pp. 231–238), written for a fixed target rather than an expectation. The second sum is the ambiguity. It depends on the ensemble and not on \(t\).

**Corollary.** The ensemble error is at most the weighted mean member error, with equality if and only if \(y_m = \bar y_w\) for every \(m\) with \(w_m > 0\). The ensemble error is strictly smaller than the best member's error if and only if the ambiguity exceeds the gap between the mean member error and the best member error.

The second sentence is the condition under which aggregation beats selection. Disagreement enters as the ambiguity. It is not sufficient. It has to exceed the amount by which the best member already beats the average member.

### Proposition 2 (uncorrelated mean-zero errors). Proof.

Suppose \(b_m = 0\), the coordinates of \(\xi_m\) are uncorrelated across \(m\), and each has variance \(\sigma_m^2\). Then each coordinate of the equal-weight average has variance \(M^{-2} \sum_m \sigma_m^2\). If \(\sigma_m^2 = \sigma^2\) for every \(m\), the variance is \(\sigma^2/M\), which is strictly smaller than \(\sigma^2\) for \(M \ge 2\).

If the variances differ, the equal-weight average can lose to the best member. For variances \((0.01, 1, 1, 1)\), the average has variance \(3.01/16 = 0.188\), which is larger than \(0.01\). Inverse-variance weights \(w_m \propto 1/\sigma_m^2\) have variance \(1/\sum_m \sigma_m^{-2}\), which is at most the smallest variance. Those weights are functions of the error variances. They are not functions of a dimension-reduction loss unless that loss identifies the variances.

### Proposition 3 (shared bias). Proof.

If \(b_m = b\) for every \(m\) and the conditions of Proposition 2 hold, the equal-weight risk in one coordinate is \(b^2 + \sigma^2/M\). Any weights that sum to 1 leave the bias equal to \(b\). If every \(b_m\) has the same sign and \(|b_m| \ge \beta > 0\), every convex combination has absolute bias at least \(\beta\).

Aggregation reduces the variance term and leaves the shared bias. A direction that is absent from every view is the case \(b\) equal to the whole signal on that direction. No convex combination creates it.

### Proposition 4 (bracketing). Proof.

If \(M = 2\), \(b_1 = c\), \(b_2 = -c\), and the noise conditions of Proposition 2 hold with a common variance, the equal-weight average has bias 0 and variance \(\sigma^2/2\). Each member has risk \(c^2 + \sigma^2\). The average is better whenever \(c \ne 0\).

This cancellation is a property of signed errors around the target. It is not the geometry of two axis projections. Proposition 5 separates the two.

### Proposition 5 (axial averages are not a rescaling). Proof.

Let \(a \ge 0\), \(b \ge 0\). The equality \((a+b)/2 = \sqrt{a^2 + b^2}\) squares to \(3a^2 - 2ab + 3b^2 = 0\). The discriminant of that quadratic in \(a\) is \(4b^2 - 36b^2 < 0\) unless \(b = 0\), and then \(a = 0\). So the average of the two axial absolute differences equals the Euclidean length only for the zero difference.

A global scale does not repair this, because the ratio \(2\sqrt{a^2+b^2}/(a+b)\) depends on \(a/b\). On the rectangle with corners \((0,0)\), \((2,0)\), \((0,1)\), \((2,1)\), the six pairwise values are

| pair | Euclidean | projection on the width | projection on the height | average |
| --- | ---: | ---: | ---: | ---: |
| width | 2 | 2 | 0 | 1 |
| height | 1 | 0 | 1 | 0.5 |
| diagonal | \(\sqrt{5}\) | 2 | 1 | 1.5 |

The scale \(2\) that repairs the width and the height sends the averaged diagonal to \(3\), and \(\sqrt{5} \approx 2.236\). Mean squared error of the width projection against the Euclidean distances is \(0.352\). Mean squared error of the average is \(0.597\). Exact numerical calculation: distance averaging is worse than keeping the better projection.

Classical MDS of the averaged matrix, an exact numerical calculation, returns a configuration whose mean squared distance error against the rectangle is \(0.387\).

### Proposition 6 (INDSCAL represents the same projections). Proof.

Let the dissimilarities be \(\delta_{ij}^{(1)} = |u_i - u_j|\) and \(\delta_{ij}^{(2)} = |v_i - v_j|\). The group configuration \(G_i = (u_i, v_i)\) with weights \(c^{(1)} = (1, 0)\) and \(c^{(2)} = (0, 1)\) has \(S = 0\).

Carroll and Chang (Psychometrika 1970, pp. 283–319) already note that two separate spaces sit in one INDSCAL model by giving each group of subjects zero weight on the other space's axes. Proposition 6 is that construction applied to coordinate projections. It is not a new model. It is the reason a consensus stress can use both axes when each view carries one of them.

The population fact does not by itself say that SMACOF returns this configuration. Section 9 records one deterministic run that does.

### Proposition 7 (a missing axis is not identified). Proof.

Suppose \(\delta_{ij}^{(m)} = |u_i - u_j|\) for every \(m\). Then \(S = 0\) at \(G_i = (u_i, 0)\) with every \(c^{(m)} = (1, 0)\). Replacing the second coordinate of \(G\) by any \(v\) and keeping every second weight at 0 leaves every fitted distance unchanged, so \(S\) remains 0. The second coordinate is not a function of the dissimilarities. Zero stress does not certify that a coordinate was recovered.

### Proposition 8 (flat loss span). Proof.

If \(\max_m L_m - L^\star \le \varepsilon \max(|L^\star|, 10^{-8})\), then \(R_\varepsilon\) is the full index set. Every larger tolerance returns the same set and the same consensus. On the Checkpoint 8 span of at most \(0.022\), every \(\varepsilon \ge 0.05\) that is applied to a loss near that span is this case whenever the absolute gap dominates the span. The S-curve reference losses near \(0.22\) in Checkpoint 11 give an absolute tolerance of about \(0.011\), and the band kept 93–99% of the restarts. The ensembles at those tolerances are almost the same object.

### Proposition 9 (a random subset raises variance). Proof.

Under the equal-variance case of Proposition 2, the average of a fixed subset of size \(k\) has variance \(\sigma^2/k\). For \(k < M\) this is strictly larger than \(\sigma^2/M\). If the loss is independent of the errors, the retained set is a random subset. Conditional on its size, the variance is larger whenever the filter drops anyone. The minimum is the full set.

### Proposition 10 (epsilon has no universal shape). Proof by finite examples.

The consensus of a retained set is the equal-weight average of the scalar estimates. The target is 0. These examples are deterministic. The tolerances are the repository rule.

**Interior optimum.** Estimates \((1, -1, 4, 4, 4, 4)\), losses \((1, 1.04, 2, 2, 2, 2)\).

| ε | kept | squared error |
| ---: | ---: | ---: |
| 0 | the estimate \(+1\) | 1 |
| 0.05 | the pair \(\pm 1\) | 0 |
| 1 | all six | \(64/9\) |

The unique best tolerance in this list is the intermediate one. It is best because the two small losses are the bracketing pair and the large losses are a one-sided bias. This is an existence result. It is not a recommendation to use \(0.05\).

**Filtering beats the full pool and the best single member.** Estimates \((1, -1, 10)\), losses \((1, 1.02, 2)\). ε = 0 keeps \(+1\) and has squared error 1. ε = 0.05 keeps \(\pm 1\) and has squared error 0. ε = 1 keeps all three and has squared error \(100/9\). The best single estimate has squared error 1. The gain over the best single member is the bracketing, which a band of width 0 does not see. The gain over the full pool is the discarded bias.

**Misleading loss.** The same estimates, losses \((3, 3, 1)\). ε = 0 and ε = 0.05 keep the estimate 10 and have squared error 100. The full pool has squared error \(100/9\). No tolerance keeps \(\pm 1\) and drops 10, because 10 has the smallest loss. The best single estimate still has squared error 1. A monotone transformation of ε cannot repair a loss that ranks the target error backwards.

**Flat span, optimum at the large-ε endpoint.** Estimates \((0.2, -0.1, 0.4, -0.3)\), losses \((0.220, 0.225, 0.228, 0.231)\). The loss span equals \(0.05 \times 0.220\). ε = 0 keeps one estimate and has squared error \(0.04\). ε = 0.05 and ε = 0.10 keep all four and have squared error \(0.0025\). Every tolerance at or above the span returns the same ensemble. The interior of the region below the span is worse. Several tolerances are exactly tied for best, and they are the ones that keep everyone.

**Shared copies.** Four estimates equal to 5 have squared error 25 at every tolerance. The band has nothing to remove.

These five rows are the examples requested in Phase D. A and C are the bracketing row and Proposition 4. B is the shared-copy row and Proposition 3. D is the misleading row. E is the filtering row. F is the interior row together with the flat row: an intermediate tolerance is optimal in one finite list and is not optimal in the other.

### Proposition 11 (the sign is not a function of the ensemble). Proof.

Let the ensemble be \(\{+1, -1\}\). The ambiguity is 1 for every target. At target 0 the ensemble error is 0 and the best member error is 1, so the average wins. At target 1 the ensemble error is 1 and the best member error is 0, so the average loses. The ensemble is the same.

**Corollary.** Any statistic of the embeddings alone has the same value in the two worlds. Pairwise neighborhood overlap, Procrustes distance, cross-embedding covariance, and the neighborhood-support matrix of Checkpoint 12 are such statistics. They cannot determine the sign in Proposition 1.

**Corollary.** Trustworthiness and a native loss are functions of the ambient sample and the embeddings. Holding both fixed, two latent targets can still disagree, as in the scalar example. Recovery of a latent that is not a function of the ambient sample is not identified by those scores. If the declared target is the ambient neighborhood graph, trustworthiness is a score for that target. It is not a score for the unfolding.

The additional information that identifies the sign is the target, or a loss that is monotone in the target error. Building the views from the latent axes supplies that information in the design. It is not available to a selector that sees only the embeddings.

## 5. Counterexamples and limitations

The rectangle is the counterexample to treating CoMDS as distance averaging. The population INDSCAL stress is 0 at the rectangle. The averaged distances are not a scale change of the Euclidean distances, and classical MDS of that average has mean squared distance error \(0.387\).

The shared-axis construction is the counterexample to reading zero stress, or high agreement, as recovery. Every view can fit the width perfectly and leave the height arbitrary.

The pair \(\{+1,-1\}\) is the counterexample to using disagreement as a selector. The same disagreement is helpful at one target and harmful at the other. Checkpoint 10 is the stored-pool version of this fact: the same range of disagreement appears with both signs in the planted factorial, and on the trained pools the CoMDS minus the trustworthiness-selected embedding is negative in 9 of 10 balanced comparisons. That last sentence is a finding from Checkpoint 10, not a new fit.

The misleading-loss list is the counterexample to "a tighter band is safer." Checkpoint 7's high-harmful cell is the planted version: the 5% band scored 0.530 and the unrestricted pool scored 0.933, because the band kept a method whose members agreed with each other.

Limitations of the propositions. The variance formulas assume uncorrelated noise. Trained restarts violate that. The identity does not. INDSCAL stress is nonconvex; Proposition 6 exhibits a minimizer and does not say every initial value reaches it. Section 9 is one initial value, the package default. Squared distance error is not balanced triplet accuracy. A configuration can improve one and not the other. The scalar examples use an average, not SMACOF. They bound the distance-average functional. They do not compute a CoMDS stress except where Section 9 says so.

## 6. Epsilon

The useful ε is the one that retains a bracketing set and drops a shared bias, which is Proposition 10's second list. That set is defined by the errors, and the loss recovers it only when the loss order agrees with the error order.

Small ε excludes the second half of a bracketing pair when the two halves differ by more than the tolerance. In the filtering list, ε = 0 has squared error 1 and ε = 0.05 has squared error 0.

Large ε includes a one-sided bias. In the interior-optimum list, ε = 1 has squared error \(64/9\).

Increasing ε helps when the added views bracket an error that the smaller set does not cancel, and when their loss still lies inside the tolerance. Increasing ε hurts when the added views share a bias. The flat list is the third possibility: past the loss span, increasing ε changes nothing.

Native loss ranks latent error when it is built to do so, as in the informative Checkpoint 7 cells, where full-pool Gibbs matched the band. It ranks latent error backwards in the misleading list and in the Checkpoint 7 misleading cell (band 0.557, pool that ignores the score 0.922). On the trained pools the loss barely varies, so the rank correlation is not a useful selector even before its sign is considered. Checkpoint 1 already recorded a probe that kept an embedding with worse trustworthiness than one it rejected.

The optimum need not be unique and need not be interior. The flat list has an interval of optimal tolerances. The shared-copy list has every tolerance optimal and none helpful. The misleading list has the full pool better than the small-ε sets and still worse than the best member.

## 7. Identifiability

Useful complementarity and shared distortion can produce the same ensemble statistics and different targets, by Proposition 11. They can also produce different ensemble statistics: bracketing views have large ambiguity, and identical copies have ambiguity 0. Large ambiguity is observable and is still not the sign. The inequality in Proposition 1 compares the ambiguity with a gap that depends on \(t\).

From the embeddings alone one can see whether the views are copies of one distance matrix or whether their distance matrices differ. One cannot see whether the common matrix is the latent metric, or whether the difference brackets it. Checkpoint 12 is the first of those observations on UMAP: support at least 0.8 overlapped the noisy observation graph at 0.80 to 0.88 and lost precision against the latent graph as the noise grew.

Bootstrap or data-perturbation stability is a property of the map from sample to embedding. A method that always drops the height coordinate is stable under perturbation of the sample and still drops the height. Stability certifies repeatability. Proposition 3 says repeatable shared bias is exactly the term aggregation does not remove. Checkpoint 11 is the empirical form: more noise, more Procrustes scatter, worse latent recovery, band still nearly inactive.

What would identify the favorable case is a target loss that the selector is allowed to see, or a generator that puts both signs of the target error into the pool for a reason that is fixed before looking at the latent score. No such generator is available from the embedding list after the fact.

## 8. Primary literature

The ambiguity identity is Krogh and Vedelsby, "Neural Network Ensembles, Cross Validation, and Active Learning," Advances in Neural Information Processing Systems 7, 1995, pp. 231–238. Proposition 1 restates it. The application to "does this embedding pool beat its best member" is a use of their inequality, not a new decomposition.

The weighted Euclidean model is the INDSCAL model of Carroll and Chang, Psychometrika 35, 1970, pp. 283–319, following Horan (1969) as they credit it. SMACOF is the majorization algorithm in the `smacof` package (de Leeuw and Mair, Journal of Statistical Software 31(3), 2009). An and Tang, arXiv:2512.15802, minimize that stress on distances computed from dimension-reduction embeddings. Bai, Wang, Long, and Hu, AAAI 2017, learn view weights for multi-view MDS. A CoMDS fit on a list of embeddings is their problem. Propositions 6 and 7 are instances of the INDSCAL weight pattern Carroll and Chang describe, including the zero-weight representation of separate spaces.

Rashomon multiplicity is Breiman, Statistical Science 16, 2001, pp. 199–231. The empirical Rashomon set with an additive tolerance is Semenova, Rudin, and Parr, arXiv:1908.01755. Sun, Huang, Parikh, and Rudin, arXiv:2604.00485, Definition 3.1, is that set for a dimension-reduction loss. Their graph set, Definition 3.2, is a set of embeddings with similar weighted high-dimensional neighbor matrices. Their Section 5 score refits one method. None of these papers asserts that thresholding the set and then running INDSCAL improves latent recovery.

Procrustes means of repeated embeddings are an existing ensemble; `research/NOVELTY.md` cites arXiv:2608.14513. Yin and Shen, arXiv:1803.00502, give a bias–variance tradeoff for the dimension of a matrix factorization. That is a choice of rank, not an average of several DR embeddings.

What this checkpoint derives, and does not attribute to those papers, is the package of finite examples in Proposition 10 and the sign-flip in Proposition 11, together with the explicit statement that the identity-model average of axial distances is not the INDSCAL group space (Proposition 5). These are short derivations. They explain the checkpoints. They are not a competing algorithm, and tractability is not a novelty claim.

## 9. Numerical verification

Two checks were specified before they were read. No UMAP, t-SNE, Isomap, or PaCMAP model was trained. Latent coordinates were used only as the evaluation target.

**Installed solver, deterministic grid.** A 5×4 grid on \([-1,1]^2\), twenty points. Complementary inputs are the exact projections \((u, 0)\) and \((0, v)\). Shared inputs are two copies of \((u, 0)\). `coMDS` was called with the package default initialization, `constraint = "indscal"`, 300 iterations. This is a software check of Propositions 6 and 7, not a sample.

| input | stress | distance-rank correlation with the grid |
| --- | ---: | ---: |
| width projection alone | — | 0.598 |
| two complementary projections | \(1.20 \times 10^{-4}\) | 0.992 |
| two copies of the width | \(6.38 \times 10^{-9}\) | 0.590 |

The complementary group axes correlate with the two grid axes at \(+1\) and \(-1\), up to order. The fitted diagonals are approximately \((0, 1.59)\) and \((1.56, 0)\): each view takes one axis. The shared group space has second-axis standard deviation \(1.3 \times 10^{-8}\). Its distance ranks match the width projection. The second-axis weights are nonzero and multiply a constant coordinate, so they do not restore the height. Exact numerical calculation on one deterministic run.

**Stored Checkpoint 11 distances.** For each of five replications and five noise scales, the embeddings kept by the 5% reference-loss band (about 24 of 25) were converted to root-mean-square-normalized upper-triangular distances. The target was the same normalization of the balanced latent coordinates. The decomposition is Proposition 1 applied to those vectors. The average is not a CoMDS embedding.

| σ | ensemble error / best member | ambiguity / mean member error | replications in which the average beats the best |
| ---: | ---: | ---: | ---: |
| 0 | 1.170 (1.148 to 1.230) | 0.082 | 0 of 5 |
| 0.05 | 1.160 (1.121 to 1.214) | 0.096 | 0 of 5 |
| 0.10 | 1.146 (1.048 to 1.220) | 0.133 | 0 of 5 |
| 0.20 | 1.106 (1.083 to 1.167) | 0.190 | 0 of 5 |
| 0.40 | 1.113 (0.871 to 1.395) | 0.244 | 1 of 5 |

An independent unbiased model with 24 equal views would put the ratio near \(1/24\). The observed ratio is near 1.1. Ambiguity grows with noise, which matches the rise in Procrustes distance, and the average remains worse than the best member in 24 of 25 cells. At σ = 0 the average is also worse than the trustworthiness-selected member in 5 of 5 replications. This is a calculation on stored embeddings. It is the shared-bias regime of Proposition 3, read through the identity of Proposition 1.

![Distance-average error on the stored UMAP restarts](../results/checkpoint13/distance_ambiguity/figures/distance_ambiguity.png)

A separate Monte Carlo, 20,000 standard normal draws, seed 0, compares the average with an oracle that picks the draw closest to the known target. For two draws the mean squared errors are 0.498 and 0.365. For eight draws they are 0.124 and 0.036. The oracle uses the target. It is the selector Proposition 11 says is not a function of the ensemble. The average's risk \(1/M\) is exact. The oracle figures are a Monte Carlo estimate of \(E[\min_m Z_m^2]\), not a dimension-reduction experiment.

The algebraic tests in `redr/tests/test_consensus_theory.py` check the identity, the rectangle, the five ε lists, and the sign flip.

## 10. Implications for REDR

Uniform aggregation of a finite list beats the best member for a squared-error target when the ambiguity exceeds the best member's advantage over the average member. In the INDSCAL model, a second route exists: views that carry different axes, with the group space equal to the target. Both routes require the favorable geometry to be present in the list.

A near-optimal loss band changes that list only when the losses spread by more than the tolerance and the loss order agrees with the target error. On the trained pools the losses do not spread. On the planted pools, Gibbs weights on a loss that tracks the error already capture the gain the band gets, and a loss that does not track the error makes the band worse than keeping everyone.

The original hope, that a uniform aggregate of near-optimal embeddings would improve on unrestricted consensus and on a strong single embedding, therefore has a precise negative form. Near-optimal, for these objectives, means "almost the whole unrestricted list." The unrestricted list shares its distortion. The identity then puts the aggregate between the average member and a point worse than the best member.

## 11. Recommendation

**STOP.**

The mechanism that would make aggregation better than selection is error bracketing, or INDSCAL axis complementarity, in the list that is actually aggregated. The mechanism that would make a Rashomon band better than the unrestricted list is a loss that ranks those errors and a span wide enough to drop the ones that do not bracket. Neither mechanism is present in the trained checkpoints. Both mechanisms, where they were planted, are already described by Krogh and Vedelsby and by Carroll and Chang, and the planted gains are already in Checkpoints 4 and 7.

No further ε sweep, seed sweep, or noise sweep on these objectives will change the identity. A different project would need a candidate generator whose errors bracket a target that is declared in advance and is observable without the latent coordinates. This checkpoint does not identify that generator. Inventing one by searching embeddings until the latent score rises would use the target as a selection rule, which Proposition 11 says is a different estimator from anything computed from the ensemble.
