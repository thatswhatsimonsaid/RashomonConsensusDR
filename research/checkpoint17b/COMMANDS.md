# Checkpoint 17B commands

The coMDS tree at `/home/ubuntu/coMDS` was not edited. Manuscript scripts were run from `coMDS-manuscript` so that `here::here` finds `R/`.

```bash
export R_LIBS_USER=/home/ubuntu/R/library
export RETICULATE_PYTHON=/home/ubuntu/comds-py/bin/python
export RENV_CONFIG_AUTOLOADER_ENABLED=false
cd /home/ubuntu/coMDS/coMDS-manuscript
```

Gaussian mixture, unmodified script, five workers, about 54 minutes:

```bash
Rscript scripts/01_gaussian_simulation.R \
  --results_dir /home/ubuntu/comds-results --verbose
```

Swiss roll inputs, Meta-Spec, Multi-SNE, and CoMDS are from the unmodified script:

```bash
Rscript scripts/02_swiss_roll_simulation.R \
  --results_dir /home/ubuntu/comds-results
```

That process was killed by the cgroup at 5:10 PM Pacific on 10 December 2026 (`pid 44194`, anon RSS about 2.5 GB, five workers at n = 1000). LoCoMDS was resumed with the same `fit_locomds` call and two multisession workers:

```bash
Rscript /agent/repos/RashomonConsensusDR/research/checkpoint17b/run_swiss_locomds_two_workers.R \
  /home/ubuntu/comds-results/swiss_roll 2
```

Olive oil uses the same functions as `scripts/03_real_data_application.R`, seed 331, and two workers, because the Swiss-roll grid was already using memory:

```bash
Rscript /agent/repos/RashomonConsensusDR/research/checkpoint17b/run_olive_two_workers.R \
  /home/ubuntu/comds-results /home/ubuntu/comds-data/olive/olive.RData 2
```

Export, author metrics, and the package-level refit:

```bash
Rscript research/checkpoint17b/export_embeddings.R \
  /home/ubuntu/comds-results/gaussian \
  research/checkpoint17b/archive/gaussian
Rscript research/checkpoint17b/authors_eval.R \
  research/checkpoint17b/archive/gaussian \
  research/checkpoint17b/archive/gaussian/authors_eval.csv
Rscript research/checkpoint17b/compare_bridge.R \
  research/checkpoint17b/archive/gaussian \
  research/checkpoint17b/archive/gaussian/bridge_tau10 10 0.5
Rscript research/checkpoint17b/compare_bridge.R \
  research/checkpoint17b/archive/gaussian \
  research/checkpoint17b/archive/gaussian/bridge_tau0.1 0.1 0.5
```

`dimRed` 0.2.6, `lle` 1.1, and `loe` 1.1 were installed from the CRAN archive URLs named in `coMDS-manuscript/renv.lock`. The first Gaussian launch died in Laplacian eigenmaps because `install.packages("dimRed")` had selected 0.2.7, which no longer contains that method.
