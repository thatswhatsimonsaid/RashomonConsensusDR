# Code guide

The pipeline that the study runners actually call is:

```text
Dataset
   |
   v
Candidate embeddings          redr/redr/train.py, redr/redr/paper_views.py
   |
   v
Native or structural loss     redr/redr/loss_validation.py, redr/redr/metrics.py
   |
   v
Empirical membership          redr/redr/rashomon.py
   |
   v
Weights                       redr/redr/rashomon.py
   |
   v
CoMDS or LoCoMDS              redr/redr/comds_bridge.py -> redr/r/fit_consensus.R
   |
   v
Scores and figures            redr/redr/metrics.py, redr/redr/intrinsic.py
```

Runners live in `redr/scripts/`. They are not a single class hierarchy. Each study script loads its own config and calls these functions.

## Shapes

An embedding is a float array of shape `(n, 2)`. Every view in one consensus call must have the same `n` and the same column count. `fit_consensus` also checks that `observation_ids`, when passed, are the same length and align the rows. The R payload is Fortran-order binary. The returned embedding is the contents of `gspace.csv`, shape `(n, 2)`, plus a `meta` dictionary with `stress` and `seconds`.

A candidate table is a pandas `DataFrame` with one row per embedding. Membership expects a loss column and a grouping column. `mark_by_loss(frame, column, epsilon, group_cols)` adds `in_rashomon`, `loss_reference`, and `loss_tolerance`. Rows in different groups are never compared. For a trained pool the group is the objective: method and neighbor count, or the `config_id` string used in Checkpoint 9. The column in those studies is the method's native loss. `redr/scripts/quickstart.py` calls the same function on \(1 - \text{trustworthiness}\). That call is a pipeline check. It is not the membership rule of the reported experiments.

Weights are a one-dimensional array with one positive entry per retained embedding. `method_balanced_weights` gives each method equal total mass. `gibbs_weights` tilts inside each method by `exp(-beta * excess / sd)` and then gives each method equal mass. `beta = 0` is uniform inside the method. This is a practical tilt, not a posterior.

## Where the pieces are

| Stage | Module | Function |
| --- | --- | --- |
| S-curve and Swiss roll | `redr/redr/manifolds.py` | `generate_s_curve`, `generate_swiss_roll` |
| An and Tang simulations | `redr/redr/paper_views.py` | `mixture_of_gaussians`, `swiss_roll`, `classical_views` |
| Parametric UMAP, InfoNCE, negative t-SNE, NCVis | `redr/redr/train.py` | `fit_cne` |
| Parametric PaCMAP | `redr/redr/train.py` | `fit_pacmap` |
| Contrastive reference loss | `redr/redr/loss_validation.py` | `contrastive_reference_loss` |
| PaCMAP reference loss | `redr/redr/loss_validation.py` | `pacmap_component_losses` |
| Membership | `redr/redr/rashomon.py` | `membership_mask`, `mark_by_loss` |
| CoMDS call | `redr/redr/comds_bridge.py` | `fit_consensus(..., kind="comds")` |
| LoCoMDS call | `redr/redr/comds_bridge.py` | `fit_consensus(..., kind="locomds", tau=0.1, percentile=0.5)` |
| Trustworthiness and triplets | `redr/redr/metrics.py` | `evaluate_embedding`, `triplet_accuracy` |
| Intrinsic scores | `redr/redr/intrinsic.py` | `intrinsic_recovery` |
| Planted square pools | `redr/redr/quality_diversity.py` | `build_pool` |

`fit_cne` passes `loss_mode` of `umap`, `infonce`, `neg`, or `nce`. Negative t-SNE uses the vendor spectrum map. NCVis does not. The alignment weight used in early checkpoints is a separate penalty. Checkpoint 8 found that changing it from 0 to 5 moved trustworthiness by at most 0.006, and later grids leave it at 0.

## Changing a study

Add a dimension-reduction method by writing a function that returns an `(n, 2)` array and a scalar loss that is meaningful for that method only. Append a row to the candidate frame with a new `method` or `config_id`. Do not put that loss in a group that already contains a different objective.

Add a synthetic data set by following `generate_s_curve`. Return `X` for the algorithm and, if there is a known unfolding, `intrinsic` with the arc in column 0 and the second coordinate in column 1. Do not pass `intrinsic` into the trainer. Score it afterwards with `intrinsic_recovery`.

Change the Rashomon tolerance by passing a different `epsilon` to `mark_by_loss`. The study configs that froze `primary_epsilon: 0.05` or `epsilon: 0.05` should stay at that value if the committed tables are the comparison. A new epsilon is a new study.

Add an aggregation baseline by calling `fit_consensus` on a subset or with a new weight vector. Subsets already implemented include the best embedding, one default per algorithm, a trustworthiness trim (`redr/redr/quality_diversity.py`, `trimmed`), and size-matched random subsets.

Add a metric by writing a function of `(x, z)` or `(intrinsic, z)` and storing it as a column. If it uses latent coordinates or labels, name the column so a reader can see that, as `intrinsic_triplet_balanced` and `eval_label_purity` do. Do not use that column to choose members.

Add replications by extending the seed list in the study config and running the script again. Existing replication directories are reused when their outputs are present.

## What not to import across objectives

`contrastive_reference_loss` evaluates one frozen neighbor graph and one negative-sample tensor. Two UMAP fits that used different `k` need two calls. `pacmap_component_losses` evaluates one frozen set of PaCMAP pairs. t-SNE membership uses scikit-learn’s `kl_divergence_` inside one perplexity. Checkpoint 9’s `config_id` in `redr/redr/cross_objective.py` is the label that keeps those calls apart.
