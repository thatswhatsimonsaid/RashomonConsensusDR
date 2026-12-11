# Checkpoint 17B — REDR bridge on the Gaussian embeddings

The archived 16 embeddings are the ones `01_gaussian_simulation.R` wrote. They were read back in the manuscript order, not alphabetical order. Every refit uses INDSCAL, Torgerson initialization, `itmax = 300`, and `eps = 1e-6`. Coordinates are compared after centering and orthogonal Procrustes, which includes a reflection.

## What matches

CoMDS with `weightlam = 0` returns stress `0.1331088337101643` and stops at iteration 47. That is the manuscript fit, twice. Procrustes RMSE against `comds.csv` is `2.4e-13`. The 15-nearest-neighbor overlap is 1 and the Spearman correlation of pairwise distances is 1. One fit takes about 45 seconds.

LoCoMDS at the selected cell, tau = 10 and percentile = 0.5, with `weightlam = 0`, returns stress `0.1769825000170678` and stops at iteration 211. That is the manuscript cell. Procrustes RMSE against the saved embedding is `3.7e-6`. Seed 1 and seed 2 differ by `3e-16`. The same statements hold at tau = 0.1 and percentile = 0.5: stress `0.2018063031963392`, iteration 224, RMSE `6.3e-6` against the cell extracted from the parallel grid, and the two seeds agree. R's random seed does not move these fits. The initialization is Torgerson.

`weightlam = 1e-6`, which `redr/r/fit_consensus.R` always passes to `locoMDS`, changes the stress in the eighth significant digit and moves the coordinates by `2.0e-6` at tau = 10 and `3.6e-6` at tau = 0.1. Iteration counts do not change. Neighborhood overlap stays 1. That gap is not a different embedding. `fit_consensus.R` was not modified. The manuscript's `weightlam = 0` and the bridge's `1e-6` can both be reported; they do not need a correction on this problem.

The selected cell and the REDR default cell are not the same embedding. Procrustes RMSE between them is 0.019, 15-nearest-neighbor overlap is 0.979, and distance Spearman correlation is 0.9996. On this dataset both still show three Gaussian blobs. The default is a different point in a flat region of the grid, not the cell the manuscript reports.

## Settings

| Setting | Manuscript experiment | `fit_consensus.R` |
| --- | --- | --- |
| `itmax` | 300 | 300 |
| `eps` | 1e-6 | 1e-6 |
| constraint | INDSCAL | INDSCAL |
| init | Torgerson | Torgerson |
| CoMDS `weightlam` | 0 | 0, or 1e-6 if a pair-weight matrix is passed |
| LoCoMDS `weightlam` | 0 | 1e-6 |
| tau, percentile | tuned; here 10 and 0.5 | arguments, default 0.1 and 0.5 |
| source weights | equal | the `weights` argument, equal when omitted |

Normalization is the package function in both paths: each distance matrix is divided by its leading singular value, and negative entries are clipped to 0. The CoMDS coordinate match says the two paths are feeding that function the same distances.

`comds_bridge.fit_consensus` writes the same arrays through `fit_consensus.R`. CoMDS stress is `0.1331088337101644`, iteration 47, Procrustes RMSE `2.6e-13` against the manuscript. LoCoMDS at tau = 10 returns stress `0.1769825065048771` and iteration 211. RMSE against the direct `weightlam = 1e-6` call is `2.0e-9`, and against the manuscript embedding is `2.4e-6`. At tau = 0.1 the stress is `0.2018063094761381`, iteration 224, RMSE `2.3e-9` against the direct `1e-6` call and `4.2e-6` against the manuscript cell. The payload path and the direct package call are the same fit.

The same comparison on the Swiss roll, at the selected cell tau = 0.001 and percentile = 0.2, agrees. CoMDS stress is `0.2728756907255476`, iteration 52, RMSE `1.7e-14`. LoCoMDS stress is `0.2778297333017902`, iteration 107, RMSE `1.2e-5` against the saved embedding. Seed 1 and seed 2 differ by `4e-16`. `weightlam = 1e-6` moves that embedding by `9e-8`. One Swiss CoMDS fit took 144 seconds and one LoCoMDS cell took about 280 seconds.

No correction was applied to `fit_consensus.R`. The optimizer matches. The caller default `tau = 0.1`, `percentile = 0.5` is a different cell, and on the Swiss roll that cell is a U rather than the sheet.
