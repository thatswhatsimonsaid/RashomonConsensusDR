# Results index

Scores and figures in this tree are the study record. Embedding arrays (`*.npy`, `*.npz`), CoMDS working directories (`fits/`), `payload.bin`, and `rscript.log` are gitignored. A path below is a committed summary unless the note says otherwise.

Checkpoint 1 and 2 figures are under [`redr/results/`](../redr/results), not here.

No files were moved for the consolidation. `summary/` is not a second copy of these tables. The claim-level index is [`research/CONSOLIDATED_FINDINGS.md`](../research/CONSOLIDATED_FINDINGS.md).

| Dataset | Experiment | Replications | Primary metric | Output | Script | Report |
| --- | --- | --- | --- | --- | --- | --- |
| S-curve, seeds 1000–1004 | S1-SCURVE-REP | 5 | balanced triplet | [`checkpoint3/s_curve_replication`](checkpoint3/s_curve_replication) | `run_intrinsic_replication.py` | [`research/CHECKPOINT_3_REPORT.md`](../research/CHECKPOINT_3_REPORT.md) |
| Swiss roll, seeds 2000–2004 | S1-SWISS-LOCK | geometry lock only | balanced triplet | [`checkpoint3/swiss_replication`](checkpoint3/swiss_replication) | `run_intrinsic_replication.py` | [`research/CHECKPOINT_3_REPORT.md`](../research/CHECKPOINT_3_REPORT.md) |
| Planted squares, seeds 7000–7024 | S4-CONTROLLED | 25 | balanced triplet | [`checkpoint3/controlled_ensembles`](checkpoint3/controlled_ensembles) | `run_controlled.py` | [`research/CHECKPOINT_3_REPORT.md`](../research/CHECKPOINT_3_REPORT.md) |
| Planted squares | S8-COMPLEMENTARY | 4 per condition | balanced triplet | [`checkpoint4/complementary`](checkpoint4/complementary) | `run_complementary.py` | [`research/CHECKPOINT_4_REPORT.md`](../research/CHECKPOINT_4_REPORT.md) |
| Planted views, seeds 9000–9003 | S8-CONTROLLED-COMDS | 4 | balanced triplet | [`checkpoint4/controlled_consensus`](checkpoint4/controlled_consensus) | `run_controlled_consensus.py` | [`research/CHECKPOINT_4_REPORT.md`](../research/CHECKPOINT_4_REPORT.md) |
| Checkpoint 4 squares | S9-BASELINES | 4 | balanced triplet | [`checkpoint5/baselines`](checkpoint5/baselines) | `run_baselines.py` | [`research/CHECKPOINT_5_REPORT.md`](../research/CHECKPOINT_5_REPORT.md) |
| Checkpoint 4 squares | S9-DISCOVERY | 3 | balanced triplet | [`checkpoint5/discovery`](checkpoint5/discovery) | `run_discovery.py` | [`research/CHECKPOINT_5_REPORT.md`](../research/CHECKPOINT_5_REPORT.md) |
| Rotated blocks | S9-ALTERNATIVES | 3 | balanced triplet | [`checkpoint5/alternatives`](checkpoint5/alternatives) | `run_alternatives.py` | [`research/CHECKPOINT_5_REPORT.md`](../research/CHECKPOINT_5_REPORT.md) |
| Gaussian mixture and Swiss roll, seed 331 | S10-PAPER-SIMS | 1 | adjusted Rand; balanced triplet | [`checkpoint6`](checkpoint6) | `run_checkpoint6.py` | [`research/CHECKPOINT_6_REPORT.md`](../research/CHECKPOINT_6_REPORT.md) |
| Planted square factorial | S10-QD | 4 | balanced triplet | [`checkpoint7/quality_diversity`](checkpoint7/quality_diversity) | `run_quality_diversity.py` | [`research/CHECKPOINT_7_REPORT.md`](../research/CHECKPOINT_7_REPORT.md) |
| Five frozen cells, seeds 21000–21003 | S10-QD-CONFIRM | 4 | balanced triplet | [`checkpoint7/confirm`](checkpoint7/confirm) | `run_quality_diversity_confirm.py` | [`research/CHECKPOINT_7_REPORT.md`](../research/CHECKPOINT_7_REPORT.md) |
| Swiss roll plus planted t-SNE | S10-DR-MECH | 4 | balanced triplet | [`checkpoint7/dr_mechanism`](checkpoint7/dr_mechanism) | `run_dr_mechanism.py` | [`research/CHECKPOINT_7_REPORT.md`](../research/CHECKPOINT_7_REPORT.md) |
| Swiss roll, S-curve, digits | S11-NATURAL | 1 each | balanced triplet | [`checkpoint8/natural_diversity`](checkpoint8/natural_diversity) | `run_natural_diversity.py` | [`research/CHECKPOINT_8_REPORT.md`](../research/CHECKPOINT_8_REPORT.md) |
| S-curve, Swiss roll, digits, nuisance S-curve | S12-CROSS | 3, and 1 nuisance | balanced triplet | [`checkpoint9/cross_objective`](checkpoint9/cross_objective) | `run_cross_objective.py` | [`research/CHECKPOINT_9_REPORT.md`](../research/CHECKPOINT_9_REPORT.md) |
| Stored tables from Checkpoints 4–9 | S13-DIAGNOSTIC | reread | balanced triplet | [`checkpoint10/diagnostic`](checkpoint10/diagnostic) | `analyze_consensus_diagnostic.py` | [`research/CHECKPOINT_10_REPORT.md`](../research/CHECKPOINT_10_REPORT.md) |
| S-curve, paired noise, seeds 11000–11004 | S14-OBS-NOISE | 5 | balanced triplet | [`checkpoint11/observation_noise`](checkpoint11/observation_noise) | `run_observation_noise.py` | [`research/CHECKPOINT_11_REPORT.md`](../research/CHECKPOINT_11_REPORT.md) |
| Stored Checkpoint 11 UMAP embeddings | S15-GRAPH-SUPPORT | 5, reread | latent 15-NN precision | [`checkpoint12/graph_support`](checkpoint12/graph_support) | `analyze_graph_support.py` | [`research/CHECKPOINT_12_REPORT.md`](../research/CHECKPOINT_12_REPORT.md) |
| Stored Checkpoint 11 distances; one 5×4 grid | S16-THEORY | 5, reread; 1 deterministic grid | squared distance error | [`checkpoint13`](checkpoint13) | `analyze_distance_ambiguity.py`; `check_indscal_projections.py` | [`research/CHECKPOINT_13_REPORT.md`](../research/CHECKPOINT_13_REPORT.md) |
| Stored Checkpoints 2 and 4 and 6–11 | diversity summary | reread | 15-neighborhood Jaccard; balanced triplet | [`diversity_summary`](diversity_summary) | `plot_diversity_summary.py` | [`research/REDR_DIVERSITY_VISUAL_SUMMARY.md`](../research/REDR_DIVERSITY_VISUAL_SUMMARY.md) |
| S-curve, seeds 14000–14004 | S17-RELIABILITY | 5 | latent 15-NN average precision | [`checkpoint14/reliability`](checkpoint14/reliability) | `run_checkpoint14.py` | [`research/CHECKPOINT_14_REPORT.md`](../research/CHECKPOINT_14_REPORT.md) |
| Four hand-built lines | S18-UNCERTAINTY | exact | necessary and possible 1-NN edges | [`checkpoint15/uncertainty`](checkpoint15/uncertainty) | `check_geometric_uncertainty.py` | [`research/CHECKPOINT_15_REPORT.md`](../research/CHECKPOINT_15_REPORT.md) |
| Stored Checkpoint 14 embeddings; stress refit | S19-KNN-AUDIT | 5, rescore and one refit | latent 15-NN average precision | [`checkpoint16/knn_audit`](checkpoint16/knn_audit) | `reanalyze_checkpoint14_knn.py` | [`research/CHECKPOINT_16_BUG_AUDIT.md`](../research/CHECKPOINT_16_BUG_AUDIT.md) |
| S-curve, \(n = 80\), seed 0 | quick start | 1 demonstration | pipeline only | [`quickstart`](quickstart) | `quickstart.py` | root [README](../README.md) |

The quick start is a pipeline check. It is not one of the studies.
