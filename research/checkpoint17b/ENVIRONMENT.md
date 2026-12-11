# Checkpoint 17B environment

The coMDS checkout is `/home/ubuntu/coMDS` at `0570fe242e249733fb49236762c4ef8ce82c295f`. That commit is the tip of `main`. The manuscript lockfile asks for R 4.4.0 and Python 3.9.19. This machine has R 4.3.3 and Python 3.12.3.

`dimRed` 0.2.7, which `install.packages` selected, does not contain `LaplacianEigenmaps`. The lockfile pins 0.2.6, and that version was installed from the CRAN archive. `lle` 1.1 and `loe` 1.1 were installed from the archive URLs in the lockfile. `coMDS` 0.0.0.9000 was installed from the local checkout. `multiSNE` 0.0.0.9000 was installed from `theorod93/multiSNE` at `19c14bec6e0b427c75243d23c7b22d483bd33188`.

Other versions used by the runs: smacof 2.1.7, uwot 0.2.5, Rtsne 0.17, phateR 1.0.7, MASS 7.3.60.0.1, furrr 0.4.0. The full `sessionInfo()` is `research/checkpoint17b/sessionInfo.txt`.

PHATE uses `/home/ubuntu/comds-py`, with `phate==2.0.0`, `numpy==2.0.2`, and `scikit-learn==1.6.1` from `coMDS-manuscript/requirements.txt`. The freeze is `research/checkpoint17b/pip-freeze.txt`.

`RENV_CONFIG_AUTOLOADER_ENABLED=false` keeps the manuscript `.Rprofile` from starting `renv`, because that project library was not restored. `R_LIBS_USER=/home/ubuntu/R/library`. No file under `/home/ubuntu/coMDS` was edited.

The first Gaussian launch failed because `dimRed` 0.2.7 rejected `LaplacianEigenmaps`. After installing 0.2.6 the same unmodified script was started again. `--verbose` was passed on that run so the log would show optimizer progress. The script default is silent.

The Gaussian script exited 0 in about 54 minutes (4:00 PM to 4:53 PM Pacific, 10 December 2026) with five workers. The same five-worker Swiss-roll script was killed by the memory cgroup at 5:10 PM Pacific (`pid 44194`, about 2.5 GB anon RSS) while the LoCoMDS grid was starting. Inputs, Meta-Spec, Multi-SNE, and CoMDS had already been saved. LoCoMDS was resumed with two multisession workers and the same `fit_locomds` call. This machine has 4 CPU cores and a cgroup near 15 GB.

Section 4.2's random forest needs `caret`, `randomForest`, and `pROC`. Installed versions are caret 7.1.0, randomForest 4.7.1.2, and pROC 1.19.1. The lockfile asks for caret 7.0-1, randomForest 4.7-1.2, and pROC 1.19.0.1. randomForest matches. caret and pROC are the current CRAN builds for R 4.3.3.

The Gaussian script exited 0 in about 54 minutes. The five-worker Swiss-roll script was killed at 5:10 PM Pacific. The two-worker resume of `fit_locomds` ran from 5:12 PM to 8:47 PM Pacific and exited 0. Olive, also with two workers, took about 1 hour 40 minutes including the random forest. Commands are in `research/checkpoint17b/COMMANDS.md`.
