# Checkpoint 17B — How Checkpoints 1–16 differ from the manuscript

These earlier checkpoints are not rerun. The comparison is methodological. A historical number is left as it was written.

## What the manuscript does

Sixteen input embeddings, in this order: PCA, classical MDS, non-metric MDS, Sammon, LLE, HLLE, Isomap, kernel PCA at sigma 0.01 and 0.001, Laplacian eigenmaps, UMAP at 30 and 50 neighbors, t-SNE at perplexity 30 and 50, PHATE at 30 and 50 neighbors. Distances are Euclidean distances of those 2-dimensional embeddings, each divided by its leading singular value. CoMDS and LoCoMDS use INDSCAL, Torgerson initialization, `itmax = 300`, `eps = 1e-6`, equal source weights, and `weightlam = 0`. LoCoMDS is the 9 by 9 grid, and the reported embedding is the cell chosen by adjusted LCMC on the original data, with the code-only distinct-points filter. The Gaussian sample has n = 600. The Swiss roll has n = 1000 and `t` on `(pi, 3.4 pi)`. The random seed is R `set.seed(331)`.

## What REDR did instead

| Choice | Manuscript | REDR checkpoints |
| --- | --- | --- |
| Candidate generator | The 16 methods above, one fit each | Checkpoints 1–5 and 7–16 use parametric UMAP, PaCMAP, and contrastive restarts, often with a Rashomon loss gate. Checkpoint 6 used an 11-method Python subset of the manuscript list. |
| Input count and diversity | 16 methods, including HLLE, Sammon, non-metric MDS, PHATE, and two settings of several methods | Checkpoint 6 omitted five methods and Meta-Spec UMAP and Multi-SNE. Later checkpoints use several restarts of a few parametric families. |
| Distance normalization | Leading singular value, inside `coMDS()` and `locoMDS()` | The bridge passes embeddings and lets the same package functions normalize. That part matches, once the embeddings match. |
| Simulation draw | R `set.seed(331)`, Swiss n = 1000, `t_max = 3.4 pi` | `paper_views.py` uses NumPy `RandomState(331)`. Checkpoint 6 used Swiss n = 400 and `t_max = 3.5 pi`. |
| LoCoMDS hyperparameters | 81 cells, plurality-k adjusted LCMC, then the distinct-points filter | `tau = 0.1`, `percentile = 0.5`, fixed in advance so LCMC stayed an evaluation metric (`redr/DECISIONS.md`). Checkpoint 6 also tried `(1.0, 0.5)` and `(0.1, 0.3)` and picked by LCMC at a single k = 20. |
| `weightlam` | 0 | LoCoMDS in `fit_consensus.R` always passes `1e-6`. CoMDS passes 0 unless a pair-weight matrix is supplied. |
| Source and pair weights | Equal sources, and LoCoMDS builds its own local pair weights | Several checkpoints add loss-based source weights or a shared pair-weight matrix. The matrix is CoMDS-only. |
| Metrics | Figures 3–5, and on real data random triplets, Spearman correlation, local LCMC, and a random forest | Adjusted Rand, trustworthiness, balanced intrinsic triplets, and the Rashomon gate. Those answer a different question. |

`itmax = 300` and `eps = 1e-6` do match the manuscript. They do not match the package defaults, which are `itmax = 100` and the same epsilon. `tau = 0.1` and `percentile = 0.5` are the package example, and they are one cell of the grid. On the Gaussian mixture that cell is twelfth by the manuscript rule. The selected cell is tau = 10, percentile = 0.5. The two pictures still both show three Gaussian blobs, so the Gaussian shape claim does not depend on the cell. The Swiss roll is the case where the cell matters. The manuscript cell is tau = 0.001 and percentile = 0.2, tied on adjusted LCMC with the other percentile-0.2 cells, and it unrolls the roll into a sheet. tau = 0.1 and percentile = 0.5, the value fixed in the earlier checkpoints, is a wide U on this draw.

## Which conclusions might need another look

Checkpoint 6 says the manuscript's LoCoMDS unfold was not reproduced, and that the best single parametric embedding beat every consensus on the Swiss roll. That run used the NumPy generator, n = 400, `t_max = 3.5 pi`, eleven input methods, and a three-point hyperparameter grid. It is a statement about that approximation. It is not a statement about `02_swiss_roll_simulation.R`. If this checkpoint recovers the unfold, the Checkpoint 6 negative result stays in the record as a property of the reduced setup, and it should not be cited as a failure of the authors' experiment.

Checkpoint 6 also says that on the Gaussian mixture every serious embedding already separates the three clusters, so consensus cannot raise adjusted Rand. The manuscript run agrees that PCA already shows the three clusters. The paper's claim for this figure is about shape, not about a classifier. That adjusted-Rand conclusion does not need to be withdrawn.

Checkpoints 1–5 and 7–16 fit CoMDS and LoCoMDS to Rashomon candidate pools. They do not claim to be Figures 3 or 4. Their tau and percentile are the package example, and their LoCoMDS fits use `weightlam = 1e-6`. A conclusion of the form "LoCoMDS, as tuned by An and Tang, did X on a Rashomon pool" would overstate those runs. A conclusion of the form "equal-weight CoMDS of this candidate pool did X" is about the pool that was actually fit. Those pools were not refit here.
