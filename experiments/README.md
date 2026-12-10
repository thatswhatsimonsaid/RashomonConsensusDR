# Simulation studies

Configurations in this directory were frozen before the consensus scores of that study were read. The runners are in [`redr/scripts/`](../redr/scripts). Outputs are under [`results/`](../results). A study that has no directory here is listed at the bottom and is invoked by its script.

Set `PYTHONPATH=redr` and `R_LIBS_USER` as in the root [README](../README.md). Historical grids were not re-run for the consolidation. Expect the committed CSV files. A runner that finds those files will resume rather than refit.

## Index

| Study | Question | Config | Script | Result |
| --- | --- | --- | --- | --- |
| [S-curve replication](study1_s_curve_replication/README.md) | Does a 5% band help once both intrinsic axes are scored? | `study1_s_curve_replication/config.yaml` | `run_intrinsic_replication.py` | `results/checkpoint3/s_curve_replication` |
| [Swiss geometry lock](study1_swiss_replication/README.md) | Same protocol, Swiss roll. Only the geometry lock was run. | `study1_swiss_replication/config.yaml` | `run_intrinsic_replication.py` | `results/checkpoint3/swiss_replication` |
| [Complementary views](study8_complementary/README.md) | Can CoMDS combine planted complementary views? | `study8_complementary/config.yaml` | `run_complementary.py` | `results/checkpoint4/complementary` |
| [Quality by diversity](study10_quality_diversity/README.md) | When does a within-method band help or hurt? | `study10_quality_diversity/config.yaml` | `run_quality_diversity.py` | `results/checkpoint7/quality_diversity` |
| [Trained pools](study11_natural_diversity/README.md) | Do those regimes occur in trained DR? | `study11_natural_diversity/config.yaml` | `run_natural_diversity.py` | `results/checkpoint8/natural_diversity` |
| [Cross-objective pools](study12_cross_objective/README.md) | Do different objectives add recoverable geometry? | `study12_cross_objective/config.yaml` | `run_cross_objective.py` | `results/checkpoint9/cross_objective` |
| [Observation noise](study14_observation_noise/README.md) | Does observation noise create useful within-objective Rashomon diversity? | `study14_observation_noise/config.yaml` | `run_observation_noise.py` | `results/checkpoint11/observation_noise` |
| [Geometric reliability](study17_reliability/README.md) | Does a loss band improve pairwise reliability scores over the full pool and the observation graph? | `study17_reliability/config.yaml` | `run_checkpoint14.py` | `results/checkpoint14/reliability` |

## Studies without a config directory

### Checkpoint 1 prototype

Hypothesis. A method-specific loss gate can be applied and the retained embeddings can be sent to CoMDS.

Data. Iris, \(n = 150\), \(p = 4\). Swiss roll, \(n = 300\). MNIST subset, \(n = 200\).

Candidates. Parametric UMAP, InfoNCE, and PaCMAP. Seeds and epoch counts are in [`redr/REPORT.md`](../redr/REPORT.md). The MNIST run is short on purpose and is not a quality claim.

Tolerance. Relative 5% band inside each method, `mark_rashomon`.

Aggregation. CoMDS and LoCoMDS, uniform and Gibbs weights. Common-knowledge UMAP from RashomonDR.

Metrics. Trustworthiness, LCMC, triplet accuracy against the observations, silhouette. Labels are evaluation-only.

Seeds. Training seeds 0, 1, 2 on Iris. One prototype run, not a multi-replication study.

Command. `PYTHONPATH=redr python redr/scripts/run_experiment.py --datasets iris`

Output. `redr/results/iris`, `redr/results/swiss`, `redr/results/mnist`.

### Checkpoint 2 loss check

Hypothesis. A reference loss with frozen neighbors ranks embeddings differently from trustworthiness.

Data. Iris and an S-curve.

Command.

```bash
PYTHONPATH=redr python redr/scripts/run_checkpoint2.py --config redr/configs/checkpoint2_iris.yaml
PYTHONPATH=redr python redr/scripts/run_checkpoint2.py --config redr/configs/checkpoint2_s_curve.yaml
```

Output. `redr/results/checkpoint2/`.

### Controlled ensembles, Checkpoint 3

Hypothesis. With a known square and a score that tracks error, compare a loss filter with size-matched and oracle pools.

Data. Planted views, not trained DR. 25 replications, seeds 7000–7024.

Command. `PYTHONPATH=redr python redr/scripts/run_controlled.py --replications 25`

Output. `results/checkpoint3/controlled_ensembles/`. Oracle rows are labeled.

### Controlled consensus mechanisms, Checkpoint 4

Hypothesis. On simulated views, compare Procrustes aggregation with CoMDS and LoCoMDS. The score is not a native loss.

Replications. 4, seeds 9000–9003.

Command. `PYTHONPATH=redr python redr/scripts/run_controlled_consensus.py --reps 4`

Output. `results/checkpoint4/controlled_consensus/`.

### Baselines, discovery, and alternatives, Checkpoint 5

Hypothesis. An unsupervised rule can find complementary blocks, and concatenation of known blocks is the standard the rule has to beat.

Data. The Checkpoint 4 squares. Baselines use seeds 4000–4003, 4200–4203, 4300–4303. Discovery uses three replications at 6000–6502. Alternatives use 8000–8602.

Metrics. Balanced and isometric intrinsic triplets. The two disagree on the stretched surface.

Commands.

```bash
PYTHONPATH=redr python redr/scripts/run_baselines.py
PYTHONPATH=redr python redr/scripts/run_discovery.py
PYTHONPATH=redr python redr/scripts/run_alternatives.py
```

Output. `results/checkpoint5/`.

### An and Tang simulations, Checkpoint 6

Hypothesis. A method-specific Rashomon set improves CoMDS on the Gaussian mixture and Swiss roll used in the source papers.

Data. `mixture_of_gaussians(331)`, \(n = 600\). Swiss roll from `paper_views.swiss_roll`, \(n = 400\), noise 0.1, seed 331. One replication each.

Candidates. Eleven classical views and thirty parametric embeddings (UMAP, InfoNCE, negative t-SNE, NCVis, PaCMAP, several seeds and alignment weights). Short CNE schedule relative to Checkpoint 8.

Tolerance. 5% native-loss band inside a family. Also an overlap band and common-knowledge UMAP.

Aggregation. Unrestricted CoMDS and LoCoMDS, uniform and balanced Rashomon CoMDS, quality weights, size-matched draws.

Metrics. Adjusted Rand and neighbor purity on the mixture. Balanced intrinsic triplet on the Swiss roll. Trustworthiness. Procrustes distance after extra noise.

Command. `PYTHONPATH=redr python redr/scripts/run_checkpoint6.py`

Output. `results/checkpoint6/`.

### Quality-diversity confirmation and Swiss mechanism, Checkpoint 7

Hypothesis. The signs in the factorial survive a new seed block, and a planted permuted t-SNE family is kept by a 5% band.

Confirmation. Five frozen cells, seeds 21000–21003, no LoCoMDS.

Mechanism. Swiss roll from `manifolds.py`, seeds 3000–3003, \(n = 180\), plus a row-rolled t-SNE family.

Commands.

```bash
PYTHONPATH=redr python redr/scripts/run_quality_diversity_confirm.py
PYTHONPATH=redr python redr/scripts/run_dr_mechanism.py
```

Output. `results/checkpoint7/confirm/`, `results/checkpoint7/dr_mechanism/`.

### Consensus diagnostic, Checkpoint 10

Hypothesis. Disagreement, trustworthiness spread, or loss span predicts when full CoMDS beats the embedding an unsupervised rule would select.

Data. The committed Checkpoint 4–9 tables. No new sample.

Command. `PYTHONPATH=redr python redr/scripts/analyze_consensus_diagnostic.py`

Output. `results/checkpoint10/diagnostic/`.

### Neighborhood support, Checkpoint 12

Hypothesis. The fraction of retained embeddings in which a pair is a 15-nearest neighbor identifies latent neighbors better than the observation graph and better than the trustworthiness-selected embedding, by a margin of 0.05 fixed in the script.

Data. Checkpoint 11 S-curve embeddings already on disk. No retraining. Latent coordinates are used only to score precision.

Command. `PYTHONPATH=redr python redr/scripts/analyze_graph_support.py`

Output. `results/checkpoint12/graph_support/`. The script prints whether the margin was met. It does not call CoMDS.

### Distance-average identity, Checkpoint 13

Hypothesis. On the stored Checkpoint 11 UMAP restarts, the average of normalized pairwise distances stays near the best member's error rather than near that error divided by the number of restarts. A separate deterministic grid checks whether CoMDS recovers two axial projections and whether it recovers a missing axis from two copies of one projection.

Data. Checkpoint 11 embeddings already on disk, plus a 5 by 4 grid generated in the script. No retraining.

Command. `PYTHONPATH=redr python redr/scripts/analyze_distance_ambiguity.py`

The grid check needs the coMDS library: `R_LIBS_USER=$HOME/R/x86_64-pc-linux-gnu-library/4.3 PYTHONPATH=redr python redr/scripts/check_indscal_projections.py`

Output. `results/checkpoint13/`. Neither script trains a dimension-reduction model.

### Geometric reliability, Checkpoint 14

Hypothesis. At ε = 0.05, a Rashomon-derived reliability score predicts latent 15-nearest neighbors better than the observation distances and better than a trustworthiness-selected embedding, and better than the same score on the unrestricted pool.

Data. Five independent S-curve draws, seeds 14000–14004, n = 150. One hundred ten new fits. Latent coordinates are evaluation only.

Command. `PYTHONPATH=redr python redr/scripts/run_checkpoint14.py`

Output. `results/checkpoint14/reliability/`. The script prints the frozen decision. It does not call CoMDS unless the exploratory gate hits. The gate did not hit.

### Geometric uncertainty, Checkpoint 15

Hypothesis. The ε-Rashomon set determines necessary and possible neighborhoods, and a loss gap bounds pairwise distances, in a way a single embedding does not. The constructions are small enough to enumerate.

Data. Four hand-built lines and four hand-built planar embeddings. No trained dimension-reduction model. No latent coordinates.

Command. `PYTHONPATH=redr python redr/scripts/check_geometric_uncertainty.py`

Output. `results/checkpoint15/uncertainty/`. The tests are `tests.test_geometric_uncertainty`.

### Nearest-neighbor audit, Checkpoint 16

Hypothesis. The helper that discarded the first column of a no-query `kneighbors` call returned neighbors 2 through \(k+1\). Correcting it changes a scientific conclusion from Checkpoints 1–15.

Data. The stored Checkpoint 14 embeddings, the same five S-curve seeds, and the original ε grid. No new t-SNE fits. Neighbor-stress is refit with the corrected training graph. Checkpoints 9, 11, and 12 are not rerun, because their embeddings are not in the clone.

Command. `PYTHONPATH=redr python redr/scripts/reanalyze_checkpoint14_knn.py`

Output. `results/checkpoint16/knn_audit/`. The tests are `tests.test_knn_indices`. The audit is [`research/CHECKPOINT_16_BUG_AUDIT.md`](../research/CHECKPOINT_16_BUG_AUDIT.md). The frozen gate still records 0 passes.
