# Checkpoint 15 — Rashomon geometric uncertainty and identifiability

8 December 2026 (America/Los_Angeles). No new dimension-reduction training. No CoMDS fit. Checkpoints 1–14 are unchanged.

**Decision: STOP.** The ε-Rashomon set can say which relationships are shared by the embeddings it contains, which are contested, and which are absent. A single embedding cannot say that. Those statements are the support trichotomy already computed in Checkpoint 12, read as necessary, possible, and excluded edges, together with a distance range. They are not a certificate about a latent manifold, and a finite optimizer pool is not a certificate about the continuous set. Sun, Huang, Parikh, and Rudin already extract persistent neighbor information. Denœux and Masson already fit interval dissimilarities and present that fit as an alternative to INDSCAL. Nothing in that list is a new consensus method.

Each result below is marked as a proof, an exact computation, a reading of a source, or an interpretation.

## 1. Executive summary

The question is what an ε-Rashomon set says about geometric relationships that one optimal embedding does not, and whether that statement is a new statistical or computational object.

A single embedding returns one distance and one neighborhood. A set of embeddings returns, for each pair, a distance range, a necessary edge, a possible edge, or an excluded edge, and a ranking that holds in every member, in some members, or in none. Those are real distinctions. They are statements about the set that was supplied. They become statements about a continuous Rashomon set only when every element of that set is in the supply, or when a separate modulus controls the elements that were not found.

Five facts close the methodological reading.

1. On a fixed candidate list and a fixed reference loss, necessary edges shrink and possible edges grow as ε grows. Exact computation on four embeddings: the directed 1-nearest-neighbor intersection goes from 4 edges to 0 when the third embedding enters, and the union goes from 4 to 8. This is Proposition 1.
2. Replacing the reference loss with the minimum of a larger list is not monotone. Losses (1.00, 1.04) at ε = 0.05 keep both. Adding a loss of 0.50 keeps only the new point. Exact computation.
3. Two embeddings with the same loss can have disjoint 1-nearest-neighbor graphs. A loss ball of radius 0 does not determine the neighborhood. Exact computation, Proposition 4.
4. The two global minima in that example differ by more than 1 in some pairwise distances. Any theorem that turns a loss gap into a distance bound needs a modulus the example does not have. With quadratic growth, the modulus is the Lipschitz constant √2 of Euclidean distance in the Frobenius norm. Proposition 5. UMAP, t-SNE, InfoNCE, and PaCMAP are invariant to rigid motions and nonconvex, so that modulus is not a global property of their losses.
5. Equation 5, Appendix B Algorithm 2, and `experiment_2.py` rank three hand-built edges in three different orders. The differences are in the published definitions, not in a numerical tolerance.

Feeding the necessary graph to CoMDS is a 0–1 pair weight in the existing `weightmat` slot. Feeding the distance range to a fitter is interval MDS (Denœux and Masson, Pattern Recognition Letters, 2000), which those authors describe as an alternative to an INDSCAL subject space, not as a modification of it. Checkpoint 4 remains the case where consensus helps, and it helps because the views were built from different directions, not because a loss band certified their edges.

## 2. Independent literature audit

This is a reading of the papers and of the committed reports. It is not a new experiment on those pools.

**What is already answered.** Question A in `research/RESEARCH_OVERVIEW.md` is answered for the trained pools: a within-method loss band does not improve CoMDS over the unrestricted pool once the band is inactive or once it only drops seeds. Question B is answered in two parts. Planted complementary views can be combined by CoMDS. Rules that do not know the blocks did not find those views. Question C is answered on the Gaussian mixture and the Swiss roll that motivated the source papers: the best single embedding beat the consensus. Questions D–F are answered in the same direction. Checkpoints 12 and 14 add the pairwise version. Neighborhood frequency does not beat the observation graph at latent 15-nearest-neighbor precision on the stored UMAP restarts, and neither frequency, distance dispersion, nor the three Sun scores beat the observation distances on the Checkpoint 14 S-curve pilot. Checkpoint 13 records the algebraic reason an average loses to the best member when the members share a bias, and records that CoMDS is INDSCAL rather than that average.

**What those answers do not say.** They do not enumerate a continuous Rashomon set. They do not prove that every near-optimal embedding of UMAP or t-SNE has the same neighborhood. They do not say that a set of embeddings contains no information beyond one of its members. The information it contains is the spread of the set.

**Sun, Huang, Parikh, and Rudin, arXiv:2604.00485.** Definition 3.1 is an additive loss ball around one dimension-reduction loss. Definition 3.2 is a set of embeddings whose weighted copies of a fixed high-dimensional adjacency are close in a soft Jaccard distance. The adjacency is the high-dimensional graph. The embedding changes weights, not which pairs exist. Section 5 then scores high-dimensional candidate neighbors by how close and stable they are in the low-dimensional embeddings, and Algorithms 1 and 2 turn the low scores into a refined graph that is handed back to the same trainer. Theorem 5.1 is a Bernstein bound on the sign of an expected score gap under i.i.d. draws from a distribution on the Rashomon set. Optimizer restarts on one sample are not those draws. The theorem certifies a comparison inside the distribution being sampled. If that distribution concentrates on one wrong neighborhood, the comparison certifies the wrong pair. Checkpoint 12 already recorded that reading.

**An and Tang, arXiv:2512.15802.** CoMDS is SMACOF with an INDSCAL constraint. Pair weights are an existing argument. LoCoMDS builds those weights from within-view short pairs. Neither objective takes a set-valued distance.

**Rashomon sets outside dimension reduction.** The prediction-model Rashomon literature, including Fisher, Rudin, and Dominici and the model-class reliance work of Semenova, Rudin, and Parr, studies multiplicity of predictors with similar loss. Variable importance can be unstable across that set. That is uncertainty about a model class. It is not a neighborhood certificate for an embedding.

**Neighborhood stability and ensembles.** Trustworthiness (Venna and Kaski) compares one embedding with the ambient sample. Bootstrap and Procrustes summaries of repeated embeddings describe the spread of a sampling or optimization distribution. Checkpoint 12's support \(s_{ij}\) is the fraction of retained embeddings in which a directed edge appears. The events \(s_{ij} = 1\), \(0 < s_{ij} < 1\), and \(s_{ij} = 0\) are exactly the necessary, possible-but-not-necessary, and excluded directed edges of that finite list. Renaming them does not create a new statistic.

**Interval dissimilarities.** Denœux and Masson (Pattern Recognition Letters 21:83–92, 2000) represent each pair by an interval and embed the objects as regions whose minimum and maximum distances approximate the interval endpoints. They write that several judges are classically handled by an INDSCAL subject space or by Procrustes comparison, and that collapsing each pair to an interval is an alternative to those analyses. A Rashomon distance range is an input of that kind.

## 3. Sun Equation 5, Appendix B, and the published code

This is a source audit. The three objects below are quoted from the sources named. The numerical ranking is an exact computation on four hand-built embeddings, checked by `tests.test_geometric_uncertainty.SunScoreAudit`.

**Equation 5, as displayed in Section 5.** For a candidate pair \((i, j)\),

\[
\mu^\star_{ij} = \operatorname{Median}_y[d^y_{ij}], \qquad
\sigma^\star_{ij} = \sqrt{\mathbb{E}_y[(d^y_{ij} - \mu^\star_{ij})^2]}, \qquad
m^\star_{ij} = \sup_y d^y_{ij},
\]

and \(M^\star\) is written once, without a pair index, as the median of \(d^y_{ij}\) over embeddings and over the candidate neighbors. The score of one test embedding \(y\) is \(d^y_{ij} + \lambda \sigma^\star_{ij}\) when \(d^y_{ij} \le M^\star\), and \(m^\star_{ij} + \lambda \sigma^\star_{ij}\) otherwise. The median \(\mu^\star_{ij}\) enters \(\sigma^\star\). It does not enter the branch. The branch can change from one test embedding to the next. \(\sigma^\star\) is the root-mean-square deviation from the median, not the standard deviation about the mean.

**Appendix B, Algorithm 2, as displayed.** The calibration statistics are the mean \(\mu_{ij}\), the maximum \(m_{ij}\), and the standard deviation \(\sigma_{ij}\). The threshold is the mean of the \(\mu_{ij}\). The branch is \(\mu_{ij} < M_{\mathrm{global}}\), which does not depend on the test embedding. The mean score then averages \(d^{(t)}_{ij} + \lambda \sigma_{ij}\) or \(m_{ij} + \lambda \sigma_{ij}\) over test embeddings. Algorithm 1 uses the same branch and averages ranks instead of values. The paper's experiments use the mean-score version.

These two displays are not approximations of each other. The branch predicate is a different function. The threshold is a different statistic. The center of \(\sigma\) is a different statistic. On a pair whose calibration distances are \(1, 1, 10\), the median is 1 and the root-mean-square deviation from it is \(\sqrt{27}\). The mean is 4 and the population standard deviation about the mean is \(\sqrt{18}\). With one test embedding at distance 1 and \(\lambda = 1\), Equation 5 returns \(1 + \sqrt{27}\). Algorithm 2's strict branch fails, because the only pair mean equals the threshold, and the score returns \(10 + \sqrt{18}\). Exact computation.

**Published `experiment_2.py`.** The file retrieved on 8 December 2026 from `https://github.com/williamsyy/RashomonDR` `code/scripts/experiment_2.py` does not implement either display. It loads embeddings whose filename label weight is at most a cutoff, computes Euclidean distances on a PaCMAP 50-nearest-neighbor candidate list, and scores each candidate by the sum of two min-max normalized terms: \(1.4826\) times the median absolute deviation, and either the pair median or the pair maximum according to whether the pair median exceeds the median of all recorded distances. There is no calibration split, no \(\lambda\), and no \(d + \lambda\sigma\) branch. The lowest scores, 10 per point for PaCMAP and 30 otherwise, are passed back as the neighbor graph of a new fit. `redr/redr/common_knowledge.py` matches that arithmetic on a rectangular distance array. The repository's Checkpoint 14 function `equation5_psi` follows the Equation 5 branch, test distance against a global median, but it computes a sample standard deviation about the mean after RMS normalization. That is a fourth reading. It is not the displayed \(\sigma^\star\).

**One list, three winners.** Calibration embeddings of four points, with coordinates

\[
(0,0),\ (1,0),\ (0,3),\ (5,0)
\qquad\text{and}\qquad
(0,0),\ (1.2,0),\ (0,3.2),\ (4,0).
\]

Test embeddings

\[
(0,0),\ (0.5,0),\ (0,10),\ (2,0)
\qquad\text{and}\qquad
(0,0),\ (6,0),\ (0,1),\ (2.5,0).
\]

Candidate edges from point 0 to points 1, 2, and 3. \(\lambda = 1\). Mean Equation 5 scores are \(0.95,\ 2.2,\ 2.75\), so edge \((0,1)\) ranks first. Mean Algorithm 2 scores are \(3.35,\ 3.3,\ 5.5\), so edge \((0,2)\) ranks first. The published-code scores on all four embeddings are \(1.000,\ 1.000,\ 0.918\), so edge \((0,3)\) ranks first. The first two published-code values differ only in the \(10^{-10}\) floor of the min-max denominator. The argmin is edge \((0,3)\).

The prose of Section 5 says the appendix operationalizes Equation 5. The appendix implements a different function, and the experiment implements a third. The audit stops there. It does not decide which of the three the authors would now prefer. It does decide that a later paper cannot cite "Sun's score" without saying which function it evaluated. Checkpoint 14 already separated the three on trained data. The separation here is an identity on integers and halves, not a sampling fluctuation.

## 4. Formal definitions

Fix one objective \(L\) and one reference value \(L_{\min}\). The repository rule, which is the rule used below unless a sentence says otherwise, keeps

\[
\mathcal{R}_\epsilon
=
\{\theta : L(\theta) \le L_{\min} + \epsilon \max(|L_{\min}|, 10^{-8})\}
\]

when \(\epsilon\) is finite and positive, keeps numerical ties within \(10^{-8}\) when \(\epsilon = 0\), and keeps every finite loss when \(\epsilon = \infty\). This is `membership_mask`. Sun's Definition 3.1 uses an additive gap \(\delta\) in place of \(\epsilon \max(|L_{\min}|, 10^{-8})\). On the four-embedding chain below, \(L_{\min} = 1\), so the two conventions assign the same set to the same number.

The continuous set is every \(\theta\) satisfying the inequality. An empirical pool is a finite list that was trained. Membership applied to the list is a subset of the list. It is not a proof that an untrained \(\theta\) with the same loss was included, and it is not a proof that no such \(\theta\) exists.

**Invariance.** Raw Euclidean distance is unchanged by \(Y \mapsto YQ + \mathbf{1}b^\top\) for an orthogonal \(Q\), including reflections, and a translation \(b\). A common positive scale multiplies every distance by that scale, so the comparison \(D_{ij} < D_{ik}\) is unchanged and the numerical range of \(D_{ij}\) is not. The \(k\)-nearest-neighbor graph is unchanged by the whole similarity. RMS normalization, center then divide by the root-mean-square of the centered row norms, is the normalization used when a range of distances is reported. It is not required for neighborhoods or for ranking comparisons. Applying it when the loss itself depends on absolute scale, as t-SNE's Student-t kernel and UMAP's low-dimensional kernel do, answers a scale-free question. It is not the level set of the loss.

**A. Distance range.** For a supplied set \(S\),

\[
\Bigl[
\inf_{Y \in S} D_{ij}(\nu(Y)),\
\sup_{Y \in S} D_{ij}(\nu(Y))
\Bigr],
\]

where \(\nu\) is the RMS map and \(D\) is Euclidean distance. If \(S\) is the continuous set and the infimum is not attained, the endpoint is an infimum, not a trained embedding.

**B. Necessary edges.** The directed \(k\)-nearest-neighbor relation of \(Y\) is \(E_k(Y)\). The necessary set is \(\bigcap_{Y \in S} E_k(Y)\). The mutual necessary set requires both directions. The either-direction necessary set requires that the unordered pair appear, in either direction, in every \(Y\). These three sets differ. On the points \((0,0),\ (1,0),\ (1.2,0)\), the directed 1-nearest-neighbor relation contains \((0,1)\) and does not contain \((1,0)\). The either-direction undirected edge \(\{0,1\}\) is present. The mutual edge is not. Exact computation.

**C. Possible edges.** \(\bigcup_{Y \in S} E_k(Y)\). A pair outside this union is excluded by \(S\). Exclusion by a finite pool is not exclusion by the continuous set.

**D. Ranking.** For indices \(i, j, k\), the comparison \(D_{ij} < D_{ik}\) is labeled always, sometimes, or never, according to the members of \(S\). The label is about \(S\). It is not a statement that the latent distance has that order.

Stability across \(S\) is not correctness. Checkpoint 14's shared-distortion control is the case where every score agrees and the latent neighborhood is missed. The definitions here do not use latent coordinates.

## 5. Theorems

### Proposition 1 (monotonicity on a fixed list). Proof.

Let the candidate list and the reference loss \(L_{\min}\) be fixed. If \(\epsilon \le \epsilon'\), the inequality defining \(\mathcal{R}_\epsilon\) is stricter than the inequality defining \(\mathcal{R}_{\epsilon'}\), so \(\mathcal{R}_\epsilon \subseteq \mathcal{R}_{\epsilon'}\). Intersection over a larger family is smaller, and union over a larger family is larger:

\[
\bigcap_{\mathcal{R}_{\epsilon'}} E_k
\subseteq
\bigcap_{\mathcal{R}_\epsilon} E_k,
\qquad
\bigcup_{\mathcal{R}_\epsilon} E_k
\subseteq
\bigcup_{\mathcal{R}_{\epsilon'}} E_k.
\]

The distance range of the smaller set is contained in the distance range of the larger set. A ranking that holds for every member of the larger set holds for every member of the smaller set. A ranking that fails for some member of the smaller set fails for some member of the larger set. The same inclusions hold for Sun's additive gap on a fixed reference, because that family is nested in the gap as well.

The proof uses only inclusion. It does not use the form of \(L\), and it does not say that the continuous set was enumerated.

### Proposition 2 (the reference loss is part of the definition). Exact computation.

Monotonicity in Proposition 1 uses one reference. If the reference is replaced by the minimum of a longer list, the retained set need not grow. Losses \(1.00\) and \(1.04\) at \(\epsilon = 0.05\) have tolerance \(0.05\) and both are kept. Adding a third loss \(0.50\) changes the reference to \(0.50\) and the tolerance to \(0.025\). The retained set is \(\{0.50\}\). The point \(1.04\) leaves. `retained_indices` returns this.

### Proposition 3 (invariance). Proof.

Let \(Y' = c\, YQ + \mathbf{1}b^\top\) with \(c > 0\) and \(Q^\top Q = I\). Then \(\|Y'_i - Y'_j\| = c\, \|Y_i - Y_j\|\). The order of distances from a fixed \(i\) is unchanged, so \(E_k(Y') = E_k(Y)\). The comparison \(D_{ij} < D_{ik}\) is unchanged. The numerical interval of raw distances is multiplied by the set of scales present in \(S\). After \(\nu\), a pure scale change is removed: \(\nu(cYQ + \mathbf{1}b^\top)\) differs from \(\nu(Y)\) by an orthogonal factor, and Euclidean distance is invariant to that factor. Exact computation: the line \((0,1,3,6)\), scaled by 3, rotated by \(90^\circ\), and translated, has the same directed 1-nearest-neighbor set, the ranking \(D_{01} < D_{02}\) remains always, and the RMS-normalized distance range of the pair of embeddings has width 0.

### Proposition 4 (a loss tie does not determine the neighborhood). Exact computation.

Let two embeddings of four points be the lines \((0, 1, 3, 6)\) and \((0, 5, 1, 6)\), and set \(L = 0\) on both and \(L = 1\) elsewhere. Both are global minimizers. Their directed 1-nearest-neighbor sets are

\[
\{(0,1),\ (1,0),\ (2,1),\ (3,2)\}
\qquad\text{and}\qquad
\{(0,2),\ (2,0),\ (1,3),\ (3,1)\}.
\]

The sets are disjoint. The intersection over the minimizer set is empty. Either singleton, which is what one optimal embedding returns, is a graph the minimizer set does not force. The largest absolute gap between the two raw distance matrices is greater than 1, against a loss gap of 0. No function of the loss gap alone bounds that geometric gap.

This objective is artificial. The proposition does not say that UMAP attains two disjoint neighborhoods at the same loss. It says that a general claim of the form "\(L(\theta) - L_{\min} \le \delta\) implies a neighborhood bound" is false unless further assumptions rule this objective out. Section 6 records what those assumptions have to contain.

### Proposition 5 (quadratic growth gives a distance bound). Proof.

Let \(\|Y - Z\|_F \le r\). For one pair,

\begin{align*}
\bigl|\|Y_i - Y_j\| - \|Z_i - Z_j\|\bigr|
&\le \|(Y_i - Z_i) - (Y_j - Z_j)\| \\
&\le \|Y_i - Z_i\| + \|Y_j - Z_j\| \\
&\le \sqrt{2}\,\|Y - Z\|_F \\
&\le \sqrt{2}\, r.
\end{align*}

The third step is Cauchy–Schwarz on the two row norms. Therefore, if every embedding in \(\mathcal{R}\) lies in a Frobenius ball of radius \(r\) about a fixed \(Y^\star\), every raw distance lies within \(\sqrt{2}\, r\) of the corresponding distance of \(Y^\star\), and the width of the raw distance range is at most \(2\sqrt{2}\, r\).

If, after a measurability convention that picks one representative from each rigid-motion orbit, \(L(Y) \ge L_{\min} + \operatorname{dist}(Y, Y^\star)^2\), then \(L(Y) \le L_{\min} + \delta\) implies \(r \le \sqrt{\delta}\) and the width is at most \(2\sqrt{2}\,\sqrt{\delta}\). At \(\delta = 0.0025\), that is \(r = 0.05\) and width at most \(0.1414\). Thirty perturbations of size exactly \(0.05\) in Frobenius norm stay inside the pairwise bound. Exact-arithmetic check of the constant, plus a floating-point check of the inequality.

The hypothesis is strong in two places. The quadratic inequality has to hold on the whole set one intends to call the Rashomon set, not only inside one basin the optimizer happened to find. And the representative of each orbit has to be fixed before the Frobenius distance is measured. Without that quotient, a rotation of \(Y^\star\) can sit at loss \(L_{\min}\) and at large Frobenius distance while having the same distances and the same neighborhood. Proposition 3 is that case: neighborhood uncertainty on one orbit is empty, and coordinate uncertainty is the whole group.

### Proposition 6 (a finite pool does not certify the continuous set). Exact computation.

Take the two lines of Proposition 4 and a third line \((0, 1.1, 3.1, 6)\), a small perturbation of the first with the same directed 1-nearest-neighbor set. Let the empirical pool be the first line and the perturbation, and let the continuous minimizer set also contain the second line. The empirical necessary set has 4 edges. The necessary set of the three embeddings is empty. Every empirical necessary edge is rejected by the omitted minimizer. The converse direction fails as well: an edge that appears only in the omitted embedding is empirically excluded and continuously possible.

No enlargement of the sample size repairs this unless the enlargement is an enumeration, or a theorem bounds the embeddings that were not returned. Proposition 5 is one such theorem. It does not apply to a pool that only explored one basin.

## 6. Counterexamples, collected

| Claim that does not hold | Construction | Result |
| --- | --- | --- |
| A loss gap of 0 fixes the 1-nearest-neighbor graph | Two lines, \(L = 0\) on both | Disjoint directed graphs |
| A loss gap of 0 fixes pairwise distances | The same two lines | Some raw distances differ by more than 1 |
| Empirical necessity is continuous necessity | Pool omits one of the two minima | 4 necessary edges become 0 |
| Larger candidate lists give nested retained sets | Losses \(1.00, 1.04\), then add \(0.50\), \(\epsilon = 0.05\) | The retained set loses \(1.04\) |
| Rigid-motion uncertainty is neighborhood uncertainty | Rotations and translations of one line | Necessary set equals possible set |
| Equation 5, Algorithm 2, and `experiment_2.py` are one score | Four embeddings, three edges | Three different winning edges |

An interpretation, not a theorem: the Checkpoint 14 neighbor-stress pools had relative loss spans \(0.019\)–\(0.030\), so \(\epsilon = 0.05\) kept every restart, and mean Procrustes distance on those full pools still ranged from \(0.050\) to \(0.301\). That is geometric spread inside a flat loss band. It is compatible with Proposition 4's warning and it is not an enumeration of the continuous set. The t-SNE pools in the same pilot had relative KL spans \(0.103\)–\(0.270\). Different initializations reached different losses and different embeddings. That is several basins, which is the setting where a local quadratic bound around one of them does not describe the others.

**Are the positive hypotheses realistic for these losses?** t-SNE's low-dimensional kernel is a function of Euclidean distance with a fixed scale, so the loss is invariant to translation, rotation, and reflection, and it is not invariant to scale. UMAP's low-dimensional similarity, and the attractive terms in parametric InfoNCE and PaCMAP, have the same rigid-motion invariance. Neighborhood questions can therefore be asked on the quotient by the rigid motions. They cannot be answered by strong convexity in the raw coordinate array, because the Hessian is degenerate along the group. After the quotient, local quadratic growth around an isolated local minimizer is a possible local property. It is not a property these losses have on the whole sublevel set. The losses are nonconvex, and the project has repeatedly found distinct embeddings with close losses. A computable global certificate of the form in Proposition 5 would require a modulus these objectives do not have. A local certificate would describe one basin. Optimizer restarts that stay in that basin would not detect another basin inside the same loss sublevel set. Proposition 6 would still apply.

## 7. Epsilon on the four-embedding list

Losses \(1.00,\ 1.02,\ 1.08,\ 1.25\). Embeddings, in that order: lines \((0,1,3,6)\), \((0,1.1,3.1,6)\), \((0,5,1,6)\), \((0,2,2.2,10)\). Directed 1-nearest neighbors. Exact computation.

| \(\epsilon\) | Retained | Necessary edges | Possible edges |
| --- | --- | --- | --- |
| 0 | 1 | 4 | 4 |
| 0.02 | 2 | 4 | 4 |
| 0.08 | 3 | 0 | 8 |
| 0.25 | 4 | 0 | 9 |
| \(\infty\) | 4 | 0 | 9 |

The sets are constant between the entry thresholds \(0,\ 0.02,\ 0.08,\ 0.25\). The figure `results/checkpoint15/uncertainty/epsilon_edge_counts.pdf` is a step plot of those values. The necessary count does not fall gradually, and it does not rise again. There is no intermediate \(\epsilon\) at which the intersection is a nontrivial refinement of the first embedding and a nontrivial restriction of the full list: the intersection is either the first graph or empty. That is this list. Proposition 1 says the direction of the change. It does not say the change is gradual or unimodal in a performance metric. There is no performance metric in the table.

The ranking \(D_{01} < D_{02}\) is always on the first line and sometimes once the third line is included, because that line places point 2 nearer to point 0 than point 1 is. The ranking flips at a loss gap of \(0.08\) relative to a reference of \(1\). The flip is a property of these four points. It was not chosen by looking at a latent label.

## 8. Numerical verification

The verification is the unit test `tests.test_geometric_uncertainty` and the script `redr/scripts/check_geometric_uncertainty.py`. Twelve tests pass. The script writes `results/checkpoint15/uncertainty/examples.json` and the step figure. No embedding was trained. No latent coordinate entered the constructions. The Lipschitz check draws 30 perturbations at Frobenius radius \(0.05\) with seed 15 and checks the inequality in Proposition 5. It does not estimate a rate.

One implementation fact turned up while defining \(E_k\), and it is separate from the propositions. `redr/redr/metrics.py` `knn_indices` requests \(k+1\) neighbors and discards the first column. On scikit-learn 1.9.1, `NearestNeighbors.kneighbors` with no query matrix already omits self, which the three-point example confirms: the true nearest index of \((0,0)\) among \((0,0),\ (1,0),\ (1.2,0)\) is 1, and `knn_indices` returns 2. Passing the training matrix as the query includes self at distance 0, and the discard is then correct. Checkpoint 14 was run in this environment with scikit-learn 1.9.1, so its neighborhood frequencies and latent-neighbor labels were computed by that helper. Trustworthiness in that pilot calls scikit-learn's own routine and is not affected. This checkpoint does not recompute Checkpoint 14 and does not change the helper, because the stored report would then describe a different function from a fresh run. The sets in this report are computed from the distance matrix.

## 9. Novelty assessment

**Necessary, possible, and excluded edges.** For a finite list these are the events \(s_{ij} = 1\), \(0 < s_{ij} < 1\), and \(s_{ij} = 0\) from Checkpoint 12. Sun's Section 5 is a different functional of low-dimensional distances on a high-dimensional candidate list, followed by a refit. Definition 3.2 is a set of embeddings, not this trichotomy. The trichotomy is also the ordinary reading of an ensemble of graphs. Calling the intersection a Rashomon object does not distinguish it from that ensemble. The new content is the negative pair of propositions: the intersection of a trained list is not the intersection of the continuous set, and a loss sublevel set does not determine the intersection without a modulus these DR losses do not globally have.

**Distance ranges.** A range of pairwise distances across an ensemble is a dispersion summary. Checkpoint 14 already measured variance, median absolute deviation, and interquartile range and found that low distance variance does not rank latent neighbors. The range is the same family of summaries. As an input to a multidimensional scaling method it is the interval dissimilarity of Denœux and Masson.

**Ranking uncertainty.** "Does \(D_{ij} < D_{ik}\) hold for every member?" is a unanimous comparison. Sun's Theorem 5.1 certifies a comparison of expected scores under an i.i.d. model. The unanimous comparison certifies nothing outside the list that was checked. An optimization bound would be new if it produced a comparison the list cannot. Proposition 5 produces a distance width, and only under quadratic growth after symmetries are removed. That hypothesis is the part that fails for the objectives in this project. The bound is not a contribution those objectives can use.

**Equation 5 versus the code.** Recording that the paper's display, the appendix, and `experiment_2.py` are three functions is an audit. Checkpoint 14 already refused to treat them as one score. The four-embedding ranking is the exact form of that refusal.

No theorem in this note is a new existence theorem for a consensus embedding.

## 10. Implications for CoMDS

CoMDS estimates one point configuration and a diagonal axis weight for each view. The geometric objects in Section 4 are set-valued.

A necessary directed graph can be placed in `weightmat` as a 0–1 matrix. That is the existing pair-weight argument, with the Checkpoint 12 support thresholded at 1. Checkpoint 1 already passed a neighborhood frequency into that slot. Thresholding it does not change the objective. It also deletes every edge that is stable in one view and absent in another. Checkpoint 4's gain came from those complementary edges. An intersection is the rule that removes them.

A distance range can be given to an interval-valued scaling method. Denœux and Masson represent objects as regions and say that this is an alternative to fitting an INDSCAL subject space to the individual dissimilarity matrices. Doing so would abandon the individual views rather than inform CoMDS. The region embedding is a different estimator. It is not a weighted INDSCAL problem, and this note does not propose to implement it. The ranges available from the project's optimizer pools are ranges of the pools, not ranges of the continuous sets, by Proposition 6.

View-specific uncertainty is a per-view weight or a per-view interval. Per-view weights are already LoCoMDS, which builds them from short pairs inside the view, and already the `weightmat` column of CoMDS. A view that preserves one axis and collapses another has small uncertainty on the collapsed distances. Proposition 4's warning applies inside the view: stability is the collapsed geometry, not the latent one. Keeping the views separate, which is what INDSCAL's axis weights do when the views really are complementary, does not require a Rashomon set. It requires the complementary views. The project has those views when they are planted and has not found them as distinct basins of one trained objective.

There is no CoMDS variant to add.

## 11. Recommended next step

Stop treating the ε-Rashomon set as a source of geometric certificates or of consensus weights. The set, when it is a trained list, describes that list. The description is monotone in ε, invariant to the symmetries that do not change neighborhoods, and capable of being empty of necessary edges while every individual embedding has a full graph. It is not a latent guarantee, and it is not distinguishable from ensemble support plus an interval of distances.

A certificate for the continuous sublevel set would be a different project: a modulus of continuity for a loss that has one, or a global optimization bound. The losses used in this repository do not supply the modulus globally. Building that modulus by changing the loss would be a new objective, not a reading of UMAP, t-SNE, InfoNCE, or PaCMAP.

**STOP.**
