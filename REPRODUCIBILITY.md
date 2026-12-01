# Reproducibility

This file records what was installed and executed while preparing the consolidation branch, and what was not re-run.

## Tested environment

| Piece | Version or pin |
| --- | --- |
| Operating system | Ubuntu 24.04 |
| Python | 3.12.3 |
| R | 4.3.3 (2024-02-29) |
| scikit-learn | 1.9.1 |
| torch | 2.15.0+cpu, from the PyTorch CPU index |
| RashomonDR | `0ab277dd5c7d68651d9c647bf333dd1667480875` |
| coMDS | `0570fe242e249733fb49236762c4ef8ce82c295f` |
| C++ | g++ 13.3.0, used to compile coMDS and Annoy |

`redr/requirements.txt` pins ranges, not these exact wheels. A later `pip install` can resolve a different torch build. The upstream commits are exact and live in [`redr/VENDOR.lock`](redr/VENDOR.lock).

System packages used here: `build-essential`, `python3-dev`, `python3-venv`, `r-base`, `r-base-dev`, and the Debian `r-cran-*` packages for Rcpp, RcppArmadillo, dplyr, FNN, forcats, furrr, ggplot2, purrr, tibble, and tidyselect. `smacof` was installed from CRAN by `redr/setup_vendor.sh`.

## Installation

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r redr/requirements.txt
export R_LIBS_USER="${HOME}/R/x86_64-pc-linux-gnu-library/4.3"
mkdir -p "${R_LIBS_USER}"
bash redr/setup_vendor.sh
```

The quick start can skip torch and `redr/requirements.txt`. It still needs numpy, scipy, scikit-learn, matplotlib, pandas, PyYAML, R, and coMDS. See the root [README](README.md).

`setup_vendor.sh` clones the two pins into `redr/vendor/` and refuses to continue if either checkout has source edits. That directory is gitignored. The script does not modify the upstream trees. PyKeOps is not installed. Parametric fits set `use_keops=False`.

Export `R_LIBS_USER` before every CoMDS call. Without it, R 4.3.3 on this machine did not see the library `setup_vendor.sh` had just installed.

## Environment check

```bash
export R_LIBS_USER="${HOME}/R/x86_64-pc-linux-gnu-library/4.3"
PYTHONPATH=redr python -m unittest discover -s redr/tests -q
PYTHONPATH=redr python redr/scripts/verify_bridge.py
PYTHONPATH=redr python redr/scripts/quickstart.py
```

On this consolidation pass those three commands were run in `.venv`.

- `unittest` reported `Ran 66 tests` and `OK`.
- `verify_bridge.py` printed `bridge ok` with CoMDS stress 0.320 and LoCoMDS stress 0.303.
- `quickstart.py` kept 4 of 5 embeddings, dropped the jittered PCA copy, and wrote stress 0.164. Its band is \(1 - \text{trustworthiness}\) at 10 neighbors. It is not the native-loss membership used in Checkpoints 2–10. The figure is `results/quickstart/comparison.png`.

`redr/tests/test_bridge.py` is the automated Python-to-R check: uniform weights match an unweighted call, a permutation of weights preserves stress, and splitting one view’s weight across a duplicate view stays close in Procrustes distance.

## Full studies

Study commands, seeds, and sample sizes are in [`experiments/README.md`](experiments/README.md). Configurations under `experiments/` were frozen before the consensus scores of that study were read. Do not edit a frozen config and then compare the new scores with the committed tables.

The historical study scripts were not re-executed for this consolidation. The committed CSV files and figures are the record of those runs. Re-running a parametric study requires the vendor install above and, for the larger grids, on the order of hours on two CPU cores. Checkpoint 9 recorded 2.76 hours of training and 1.13 hours of consensus fits for 488 candidates, with peak resident memory about 0.85 GB.

Scores, summaries, and PNG figures are committed. `payload.bin` and `rscript.log` are gitignored. `results/**/*.npy` and `results/**/*.npz` are gitignored, so a later study refits an embedding when that array is missing. Checkpoint 2 committed its small candidate arrays under `redr/results/checkpoint2/`. CoMDS coordinate files `gspace.csv` and `sps.csv`, and the stress note `meta.txt`, are committed for Checkpoints 2, 6, and 7 because `gspace.csv` is the consensus embedding and Checkpoint 6 reads it when drawing the comparison figure.

## Seeds

Each study config names its data seeds and training seeds. The runners pass those integers to NumPy, scikit-learn, and the parametric trainers. Evaluation triplets are drawn with a separate seed, stored as `triplets.npy` when the runner writes them, and reused for every embedding in that replication. Latent coordinates are not passed to trainers.

Two Swiss-roll generators exist and they are not the same. `redr/redr/manifolds.py` matches scikit-learn’s `make_swiss_roll` draw order and integrates arc length. `redr/redr/paper_views.py` follows the An and Tang simulation used in Checkpoint 6. The study notes say which one a script calls.

## Data

Synthetic data are generated in code. Digits are the scikit-learn digits set, stratified to the sample size in the study config. MNIST in Checkpoint 1 used the subset already supported by the RashomonDR checkout. COIL-20 was not run. No external data file is required for the committed studies.

## Caching

A runner that finds `candidates.csv` or an embedding `.npy` reloads it instead of refitting. Delete that file to force a refit. Consensus fits write `gspace.csv`, `sps.csv`, and `meta.txt`. The first of those is the embedding. `payload.bin` and `rscript.log` in the same directory are gitignored.

## What this pass did not reproduce

The Checkpoint 1–9 training grids, the Checkpoint 7 factorial, and the Checkpoint 6 classical grids were not refit. Their numbers in the reports are the committed outputs. Checkpoint 10 only reread those tables. `redr/scripts/analyze_consensus_diagnostic.py` was run when that checkpoint was written. It was not required again for the documentation pass.

No SLURM array was submitted. `experiments/study1_s_curve_replication/generate_sbatch_arrays.py` and the matching script under `experiments/study8_complementary/` write batch scripts. They are not a completed cluster study.

## Known limitations

Annoy needs `python3-dev` to compile. coMDS needs a C++ toolchain and the R packages listed above. If `Rscript` cannot find `coMDS`, `R_LIBS_USER` is unset or points at a different directory than the install.

Parametric training imports `cne` and `parampacmap` from the vendored checkouts. The unit tests `test_reference_loss.py` and `test_product.py` import those modules through `redr.loss_validation`. They fail with `ModuleNotFoundError` until torch and `setup_vendor.sh` have been run. The other tests do not need them.
