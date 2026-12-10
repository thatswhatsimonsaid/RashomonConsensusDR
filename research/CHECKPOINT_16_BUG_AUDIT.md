# Checkpoint 16 — Nearest-neighbor bug audit

8 December 2026 (America/Los_Angeles). The nearest-neighbor helper is corrected. Checkpoint 14 is rescored on its stored embeddings, and the neighbor-stress families are refit because their training graph used the helper. No consensus method is added. The historical checkpoint reports are not rewritten. A pointer is in `research/ERRATA.md`.

**Decision: CONCLUSIONS UNCHANGED.** The corrected neighborhoods raise average precision, and they raise the observation-distance baseline by about the same amount. The frozen Checkpoint 14 gate still records 0 passes on the stored embeddings and 0 passes on the stress refit. The 5% band still keeps every corrected neighbor-stress restart. Shared collapse still fails to identify latent neighbors. The numerical tables move. The REDR findings do not.

Each block is marked as an exact computation, a rescore of stored arrays, a matched-protocol refit, or an interpretation.

## 1. Executive summary

On scikit-learn 1.9.1, `NearestNeighbors.kneighbors` with no query matrix already omits each point itself. `knn_indices` asked for \(k+1\) neighbors and discarded the first column. The discarded column is the true nearest neighbor. What remains is neighbors 2 through \(k+1\).

The same slice is not a safe repair when the query is passed in. On an exact duplicate, scikit-learn can list the other copy before the query index. Dropping the first column then keeps the point as a neighbor of itself.

The corrected helper ranks a pairwise distance matrix with the diagonal set to infinity. Ties keep the smaller index. It does not depend on whether `kneighbors` includes self.

On the S-curve draws from Checkpoint 14, the old and new 15-nearest-neighbor graphs share 14 of 15 neighbors. Their pointwise Jaccard is 0.875, which is \((k-1)/(k+1)\) at \(k = 15\). The shift is exactly one neighbor.

Rescoring the stored Checkpoint 14 embeddings with the true 15- and 40-nearest neighbors raises Equation 5 average precision for t-SNE from 0.691 to 0.794 where the score is defined, and raises the observation baseline from 0.708 to 0.812. The Equation 5 score remains below that baseline on two of the three seeds where it is defined, and exceeds it by 0.004 on the third. Equation 5's gain over the unrestricted pool is at most 0.008. The gate needs 0.05 and 0.02. Nothing passes. Neighbor-stress refit with the true 15-nearest-neighbor graph has relative loss spans 0.016 to 0.040, so ε = 0.05 still keeps 6 of 6 embeddings in all five datasets.

## 2. Verification of the bug

Exact computation on scikit-learn 1.9.1. The regression tests are `tests.test_knn_indices`.

**Three points.** Coordinates \((0,0),\ (1,0),\ (1.2,0)\). The true nearest neighbor of the origin is index 1, at distance 1. The no-query call returns indices \((1, 2)\) for that row. Discarding the first column leaves index 2, at distance 1.2.

**Irregular cloud.** Twelve standard normal points in three dimensions, seed 0, at \(k \in \{1, 3, 5\}\). The corrected helper matches an independent distance-matrix ranking on every row.

**Several \(k\).** The same cloud, and \(k = n-1\) on three points. Each row has exactly \(k\) neighbors, and the row index is absent.

**Duplicates.** Two copies of the origin, plus points at distance 1 and 3. Each copy's nearest other point is the other copy. Querying with the training matrix and discarding the first column keeps a self-index for at least one row, because the duplicate is listed first. The corrected helper returns the other copy and never the row itself.

**Ties.** The unit square. The origin is equidistant from \((1,0)\) and \((0,1)\). The corrected ranking keeps the smaller index, 1, and then 2. A second run of the same array returns the same indices.

**What the failure depends on.** It depends on calling `kneighbors` without a query and then discarding column 0. That call, on this installed version, already excludes self. Passing the training matrix includes a distance-zero match, and discarding column 0 is then correct for the three-point line and incorrect for the duplicate. The corrected code uses neither convention. It was not run on an older scikit-learn, so this note does not claim that every past environment had the no-query exclusion. Checkpoint 14 was scored in this environment, on 1.9.1, so its neighborhood statistics used the shifted graphs.

## 3. The correction

`knn_indices` now builds the full Euclidean distance matrix, sets the diagonal to infinity, and takes the first \(k\) columns of a stable argsort. \(k\) must be an integer in \(1, \ldots, n-1\). The same function is now the only neighbor constructor in:

- `redr/redr/metrics.py` (`neighborhood_preservation`, `lcmc`, `continuity`, `knn_classification_accuracy`)
- `redr/redr/entropy.py` `knn_adjacency`, and therefore `pairwise_neighborhood_overlap`
- `redr/redr/rashomon.py` `vote_weights`, `edge_weight_matrix`, `mean_vote_entropy`
- `redr/redr/train.py` `high_d_neighbors`
- `redr/redr/common_knowledge.py` `candidate_edges`
- `redr/redr/graph_support.py` and `redr/redr/reliability.py`, which already called `knn_indices`
- `redr/redr/neighbor_stress.py`, which builds the training graph from `knn_indices`
- `redr/redr/geometric_uncertainty.py` `neighbor_indices`
- `redr/scripts/plot_diversity_summary.py`

`score_checkpoint6_geometry.py` `_end_gap` calls `kneighbors` with the embedding as the query and uses distances from column 1 onward as a scale. For rows without a duplicate, column 0 is self and the scale is a distance to a real neighbor. That is not the no-query bug. It was left as written.

Twelve new assertions cover the cases in Section 2. The existing reliability, graph-support, and geometric-uncertainty tests pass with the corrected helper.

## 4. Dependency and impact

| Checkpoint | Where the helper enters | Role | Recomputed here | Could the conclusion move |
| --- | --- | --- | --- | --- |
| 1–2 | `high_d_neighbors`, `edge_weight_matrix`, probe graphs | Training graph and a CoMDS weight | No. Embeddings and the Iris table stay as stored. | The stored Iris weight result was not recomputed. Later gates do not rest on that number. |
| 3, 6, 8, 9 | `high_d_neighbors` for the parametric graph; `knn_indices` for preservation, overlap, and some probes | Training graph and descriptive overlap | No. Those embedding arrays are not in the clone. | Triplet accuracy does not use the helper. Overlap between two embeddings used the same shifted graph on both sides. On the stored Checkpoint 14 t-SNE pools the graph Jaccard moves by 0.009 to 0.032. That is smaller than the Checkpoint 9 within-config versus between-algorithm gap. |
| 10 | Reads stored Checkpoint 4–9 tables | No new neighbor call | Not recomputed | The diagnostic reads those tables. Triplet contrasts in it do not use the helper. |
| 11 | `high_d_neighbors` during training; preservation, continuity, and graph overlap at scoring | Training graph and descriptive neighborhood scores | No. The `.npy` files are gitignored and absent. | Loss spans and balanced triplets do not use the helper. Neighborhood-overlap columns do. |
| 12 | `knn_indices` for latent labels, the observation graph, and support | Evaluation only, on Checkpoint 11 embeddings | No. The embeddings are absent. | The analogous Checkpoint 14 comparison, support versus the observation graph, still loses after the correction. |
| 13 | Distance identities and one INDSCAL grid | No neighbor ranking in the proofs | Unchanged | The identities do not use `knn_indices`. |
| 14 | `knn_indices` for candidate edges, latent labels, support, and the neighbor-stress training graph. Trustworthiness is scikit-learn's routine. | Evaluation, and training for stress only | Yes. Stored arrays rescored. Stress refit. | Gate still fails. See Section 5. |
| 15 | Distance-matrix neighborhoods in the new module. The report described the bug and did not use `knn_indices` for its examples. | Audit, not a result that used the bug | The description is now the corrected helper. The four-line examples were already distance-matrix rankings. | The Stop decision did not depend on the shifted helper. |
| Diversity summary | `_knn` in the plot script, same no-query slice. The committed overlap tables come from earlier checkpoint CSVs. | Figure code and inherited tables | The script now calls `knn_indices`. The committed CSVs were not regenerated. | Panel D and the triplet contrasts do not use the helper. Overlap numbers inherit Checkpoints 8–9. |

Balanced intrinsic triplet accuracy compares distances on sampled triples. It does not call the helper. Scikit-learn `trustworthiness` is a separate routine. Loss-band membership compares scalar losses. Those three are unaffected as calculations. A model whose training graph was the shifted neighbor graph has a loss that belongs to that graph. Section 5 refits the one training graph this checkpoint can refit cheaply.

## 5. Checkpoint 14, paired

The stored file `results/checkpoint14/reliability/embeddings.npz` is present on this machine and is gitignored, so it is not in the clone a fresh checkout would see. The rescore uses that local archive and the committed `fits.csv` losses. It is a rescore of those arrays, not a new t-SNE run. t-SNE does not build its graph with `knn_indices`.

Candidate edges are the corrected ambient 40-nearest neighbors. Labels are the corrected latent 15-nearest neighbors of the balanced intrinsic coordinates. The reliability statistics, the ε grid, and `restriction_helps` are the original definitions. `equation5_psi` is still the branch from Equation 5 with a mean-centered sample standard deviation on RMS-normalized distances. It was not replaced by the displayed root-mean-square formula. The script is `redr/scripts/reanalyze_checkpoint14_knn.py`. Tables are under `results/checkpoint16/knn_audit/`.

**Graph shift.** Exact computation on the five S-curve draws. Ambient coordinates, intrinsic coordinates, and the first stored t-SNE initialization all give the same two numbers. At \(k = 15\), the mean fraction of old neighbors that are among the true 15 is 0.933, and the mean pointwise Jaccard is 0.875. At \(k = 40\) the shared fraction is 0.975 and the Jaccard is 0.951. Those are \((k-1)/k\) and \((k-1)/(k+1)\). The old graph is the true graph with the nearest neighbor removed and neighbor \(k+1\) added.

**Retention.** On the stored arrays, \(n\) retained and the retained fraction at every grid ε match the original file. Membership does not read neighborhoods. ε = 0.05 still keeps all 6 neighbor-stress embeddings and, for t-SNE, 1, 4, 4, 2, and 4 of 6.

**Average precision at ε = 0.05.** Means skip undefined scores. Observation average precision moves from 0.708 to 0.812. The positive rate moves from 0.327 to 0.344. The true nearest neighbors are an easier positive class than neighbors 2 through 16, and the baseline moves with them.

| Family | Statistic | Old AP | Corrected AP | Corrected minus observation | Corrected minus unrestricted |
| --- | --- | --- | --- | --- | --- |
| t-SNE | Equation 5 branch | 0.691 (3/5) | 0.794 (3/5) | −0.016 | +0.006 |
| t-SNE | Appendix B | 0.690 (3/5) | 0.793 (3/5) | −0.017 | +0.009 |
| t-SNE | Published code | 0.687 (4/5) | 0.788 (4/5) | −0.022 | +0.019 |
| t-SNE | − squared-distance variance | 0.653 (4/5) | 0.747 (4/5) | −0.064 | +0.002 |
| t-SNE | Neighborhood frequency | 0.564 (4/5) | 0.620 (4/5) | −0.190 | −0.025 |
| stress, stored | Equation 5 branch | 0.605 | 0.682 | −0.130 | 0 |
| stress, stored | Neighborhood frequency | 0.512 | 0.578 | −0.234 | 0 |

The t-SNE Equation 5 differences from the corrected observation baseline, on the three seeds with a defined score, are −0.029, −0.022, and +0.004. The differences from the unrestricted pool are +0.008, +0.005, and +0.003. Seed 14004 beats the observation distances by 0.004 and the selected embedding by 0.002. Appendix B on that same seed beats the observation distances by 0.004. The largest unrestricted excess anywhere in the eligible ε = 0.05 table is 0.045, for the published-code score on t-SNE seed 14003. That row is 0.008 below the observation baseline and 0.002 below the selected embedding, and the retained fraction is 0.33. The gate requires a 0.05 margin over both baselines and a 0.02 margin over the unrestricted pool, on at least 4 of 5 seeds, with a retained fraction of at most 0.95. The pass count is 0, as it was before the correction. No grid row of an eligible family satisfies `restriction_helps` after the correction.

**Stress refit.** Matched protocol: same seeds, same initialization seeds, same repulsion sample, same step count, with the training graph equal to the true \(k\) nearest neighbors. Relative loss spans are 0.016, 0.040, 0.036, 0.017, and 0.025. ε = 0.05 keeps 6 of 6 in every dataset. Equation 5 average precision averages 0.695 against the observation baseline 0.812. The gate pass count is 0. The stored stress embeddings remain the record of the original pilot. The refit is the corrected-graph sensitivity, not a replacement of `embeddings.npz`.

**Controls.** The planted regimes are functions of the dataset seed and the neighbor helper, so they were recomputed exactly. Prevalence moves from 0.327 to 0.344. Observation average precision moves from 0.708 to 0.812.

| Regime | Statistic | Old AP | Corrected AP |
| --- | --- | --- | --- |
| Independent noise | Neighborhood frequency | 0.991 | 0.995 |
| Independent noise | − distance variance | 0.334 | 0.359 |
| Independent noise | − squared-distance variance | 0.791 | 0.896 |
| Shared distortion | Neighborhood frequency | 0.353 | 0.394 |
| Shared distortion | Equation 5 branch | 0.408 | 0.468 |
| Complementary | Equation 5 branch | 0.424 | 0.473 |
| Complementary | Appendix B | 0.873 | 0.954 |

Squared-distance variance still ranks latent neighbors under independent noise and still beats the observation baseline there (0.896 against 0.812). Distance variance still sits at the prevalence. Shared distortion still sits near the prevalence and far below the observation baseline. Equation 5 and Appendix B still disagree on the complementary construction (0.473 against 0.954). The mechanisms are the same ones Checkpoint 14 reported.

The figure `results/checkpoint16/knn_audit/epsilon_precision_paired.pdf` plots the old and corrected curves. The corrected observation baseline is the upper horizontal line. The corrected Equation 5 curve approaches it and does not clear it.

## 6. Other checkpoints

Checkpoints 9, 11, and 12 cannot be rescored from this clone. Their embedding arrays are gitignored and are not on disk. The committed CSVs keep the original numbers.

What can be said without those arrays:

- Embedding-versus-embedding overlap used one shifted graph on both sides. On the five stored t-SNE pools, mean directed graph Jaccard at \(k = 15\) rises by 0.023, 0.019, 0.009, 0.032, and 0.031 when both sides are corrected. Checkpoint 9's within-configuration overlap is about 0.82 and its between-algorithm overlap is about 0.55. A shift of three hundredths does not exchange those two.
- Checkpoint 12 compared support with an observation graph that was built by the same helper. The Checkpoint 14 analogue of that comparison, after the correction, still has support average precision 0.620 against an observation baseline of 0.812.
- Checkpoint 11's claim that the 5% band keeps almost all parametric restarts is a statement about stored losses. The helper does not enter `membership_mask`. The claim is about the runs that were trained, including whatever neighbor graph those runs used.
- Balanced triplet columns in Checkpoints 8–13 do not use the helper. Scikit-learn trustworthiness does not use it.

No visualization was regenerated from missing embeddings. The diversity-summary script will use the corrected helper on a future run. The committed figure and CSVs are the original outputs.

## 7. Sun's three scores

Re-read against the sources already used in Checkpoint 15, and against `experiment_2.py` as retrieved from `williamsyy/RashomonDR` on 8 December 2026. The exact ranking test in `tests.test_geometric_uncertainty.SunScoreAudit` still passes.

**Section 5, Equation 5, as displayed.** \(\sigma^\star_{ij}\) is the root-mean-square deviation of \(d^y_{ij}\) from the pair median \(\mu^\star_{ij}\). The branch compares the test distance with a single median \(M^\star\). The displayed formula uses raw distances.

**`equation5_psi` in Checkpoint 14.** The branch matches that case split: test distance against the median of the calibration distances. The penalty is the sample standard deviation about the mean, with one degree of freedom, after RMS normalization. The docstring now says so. The arithmetic was not changed, because the Checkpoint 14 tables were computed with it. `literal_equation5` is the displayed root-mean-square formula on raw distances. On calibration distances \(1, 1, 10\) and a test distance of 1, it returns \(1 + \sqrt{27}\). The Checkpoint 14 function is not that number.

**Appendix B, Algorithm 2.** The branch is the calibration mean against the mean of the calibration means. It does not see the test distance. \(\sigma\) is a standard deviation about the mean. `appendix_algorithm2` follows that display. On the same one-pair example it returns \(10 + \sqrt{18}\).

**`experiment_2.py`.** Robust dispersion \(1.4826\) times the median absolute deviation, plus a min-max normalized median-or-maximum term. No calibration split and no \(\lambda\). `published_code_score` matches that block.

On the four-embedding example from Checkpoint 15, the three procedures still select three different edges: Equation 5 selects \((0,1)\), Algorithm 2 selects \((0,2)\), and the published code selects \((0,3)\). The Checkpoint 14 rescore keeps these as separate columns. The gate column named Equation 5 is `equation5_psi`, the function the original pilot called.

## 8. What changes and what does not

1. **Affected numbers.** Every average precision, precision, overlap, continuity, LCMC, neighborhood-preservation, and \(k\)-NN classification score that called the old helper. Checkpoint 14's rescored average precisions rise by about 0.05 to 0.10. The observation baseline rises from 0.708 to 0.812. Planted-control average precisions rise by a similar amount. Within-pool t-SNE graph Jaccard rises by about 0.01 to 0.03.
2. **Results that stay valid as computed.** Balanced intrinsic triplet accuracy. Scikit-learn trustworthiness. Loss values, retained counts, and ε membership for a fixed list of stored losses. Checkpoint 13's identities. Checkpoint 15's distance-matrix examples and its three-way score ranking. The Checkpoint 14 gate outcome, which remains 0 passes.
3. **The gate.** Corrected Checkpoint 14 still fails the prespecified rule, on the stored embeddings and on the stress refit. Confirmation seeds were not run. No statistic is being promoted.
4. **Latent-neighbor identification.** The corrected scores are higher because the positive class is the true nearest neighbors. They do not beat the corrected observation distances by the frozen margin, except for a 0.004 excess on one t-SNE seed. Neighborhood frequency remains about 0.19 below the observation baseline. Squared-distance variance still fails on the trained pools and still succeeds on the planted unbiased copies.
5. **The 5% band.** Membership of the stored lists is unchanged. The corrected-graph neighbor-stress refit still has relative spans below 0.05 and still retains every restart at ε = 0.05. The inactive-band finding is not an artifact of the shifted neighbor index.
6. **Shared distortion.** The corrected shared-distortion control still has average precision near the prevalence (support 0.394, prevalence 0.344) and far below the observation baseline (0.812). Agreement across copies of one wrong map still does not recover the latent neighbors.
7. **CoMDS.** The correction does not supply a reliability weight that passes the gate. No consensus fit was added.

A higher average precision with a higher baseline is a change of the positive class, not evidence that a rejected comparison has become a passing one.

## 9. Recommended next step

Keep the corrected helper. Treat Checkpoint 14's published average precisions as the shifted-neighbor versions, with the paired corrected values in `results/checkpoint16/knn_audit/`. Do not open a reliability-weighted CoMDS experiment on the strength of this correction.

**CONCLUSIONS UNCHANGED.**
