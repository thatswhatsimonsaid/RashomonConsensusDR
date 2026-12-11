# Checkpoint 17B — Status

An and Tang, arXiv:2512.15802, commit `0570fe242e249733fb49236762c4ef8ce82c295f`. That commit is the tip of the upstream `main` branch. The previously pinned commit and the current manuscript are the same tree. No file under `/home/ubuntu/coMDS` was edited.

## What was recovered

The Gaussian mixture recovers Figure 3. CoMDS and LoCoMDS keep three Gaussian-shaped clusters, with clusters 1 and 2 adjacent and cluster 3 apart. t-SNE and UMAP tighten them, UMAP has one stray point, HLLE, PHATE, and Laplacian eigenmaps distort them, and Meta-Spec and Multi-SNE introduce crescents, rings, and curves. Report: `research/CHECKPOINT_17B_GAUSSIAN.md`.

The Swiss roll recovers Figure 4. PCA leaves the roll folded. t-SNE and UMAP open it and break it into pieces. CoMDS makes the U. The selected LoCoMDS cell makes the sheet. Report: `research/CHECKPOINT_17B_SWISS.md`.

Olive oil recovers the Section 4.1 description on one real dataset. PCA and kernel PCA are diffuse, t-SNE and UMAP are tight, HLLE is a spike from two West-Liguria points, and CoMDS and LoCoMDS keep the regions. Coast-Sardinia lies between the South-Apulia and West-Liguria centroids. The nine-dataset Section 4.2 ranking was not run. Report: `research/CHECKPOINT_17B_OLIVE.md`.

## Bridge

`fit_consensus.R` reproduces the package when it is given the same embeddings, the same tau, and the same percentile. On both datasets the Procrustes gap is at most about `1e-5`, the stress and the iteration count match, and R's seed does not move the fit. `weightlam = 1e-6` versus the manuscript's 0 changes coordinates by `1e-7` to `4e-6`. That is not a different embedding, so the historical default was left in place. Report: `research/CHECKPOINT_17B_BRIDGE.md`.

The historical tau and percentile are not the manuscript's selected cell. On the Gaussian mixture both cells are three blobs. On the Swiss roll the historical cell is a U and the selected cell is the sheet. The mapping of the paper onto the code, including that difference, is `research/CHECKPOINT_17B_PAPER_CODE_MAP.md`. How Checkpoints 1–16 differ is `research/CHECKPOINT_17B_HISTORICAL.md`.

## Runtime

This machine has 4 CPU cores and a memory cgroup near 15 GB. There is no GPU.

| Run | Workers | Wall time | Notes |
| --- | --- | --- | --- |
| Gaussian, unmodified script | 5 | about 54 minutes | 4:00–4:53 PM Pacific, 10 December 2026 |
| Swiss inputs, Meta-Spec, Multi-SNE, CoMDS | 5, then the grid | about 12 minutes to the crash | Five workers at n = 1000 were killed |
| Swiss LoCoMDS resume | 2 | 3 hours 35 minutes | 5:12–8:47 PM Pacific |
| Olive, full case study | 2 | about 1 hour 40 minutes | Includes the random forest |
| One Gaussian CoMDS fit | 1 | about 45 seconds | |
| One Gaussian LoCoMDS cell | 1 | about 3 minutes | |
| One Swiss CoMDS fit | 1 | 144 seconds | |
| One Swiss LoCoMDS cell | 1 | about 280 seconds | |

The other eight real datasets were not started.

## Remaining discrepancies

R is 4.3.3 rather than the lockfile's 4.4.0, and PHATE's Python is 3.12 rather than 3.9. `dimRed` had to be pinned to 0.2.6 because 0.2.7 no longer contains Laplacian eigenmaps. `caret` 7.1.0 and `pROC` 1.19.1 are newer than the lockfile; the olive random-forest column can move with caret. The triplet, Spearman, and LCMC columns do not.

The Swiss and olive grids used two workers instead of the script's five. The initialization is Torgerson, the refits match the saved embeddings, and the worker count is not a change to the mathematics.

Outside a neighborhood, LoCoMDS uses pair weight `1e-12` rather than zero. The distinct-points filter is in `fit_locomds` and is not in Section 2.2. On these three datasets it did not change the selected cell. On the Swiss roll the winning adjusted LCMC is shared by the percentile-0.2 cells, and the reported tau is the first of that tie.

Authors' ambient triplet and Spearman scores on the Swiss roll prefer PCA to LoCoMDS, because those scores use the rolled distances. They are not evidence against Figure 4. The intrinsic diagnostic, which was not used to tune anything, ranks the selected LoCoMDS cell ahead of CoMDS on the balanced latent rectangle.

Exact coordinate agreement with the printed figures was not required and was not claimed.

## Recommendation for Checkpoint 17C

The original methodology runs, the experimental settings are identified, and the two synthetic figures come out as the paper describes. The REDR bridge is faithful when the cell it is asked for is the cell the manuscript fit. It is not a substitute for the manuscript's tuning: asking it for tau = 0.1 and percentile = 0.5 does not produce the Swiss-roll sheet.

Checkpoint 17C can treat CoMDS and LoCoMDS as known algorithms. A combination with Sun's framework should either run the 81-cell adjusted-LCMC selection on the original data, or label a fixed cell as a REDR choice and not as An and Tang's selected embedding. The Swiss-roll result says that label matters. This checkpoint does not start that combination.
