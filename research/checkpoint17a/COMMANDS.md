# Checkpoint 17A commands

All of these invoke the unmodified scripts in `/home/ubuntu/RashomonDR` at `0ab277d`. `PYTHONPATH` points at `code/scripts` so `data.py` and `evaluation.py` import. Nothing in that tree was patched.

```bash
export PYTHONPATH=/home/ubuntu/RashomonDR/code/scripts
export PYTHONUNBUFFERED=1
PY=/home/ubuntu/rashomon-venv/bin/python
```

## Smoke stand-in

The stand-in is 400 points in 32 dimensions, four spherical Gaussians, generator seed 17. It is stored as `USPS.npy` and `USPS_labels.npy` only because `data_prep("USPS")` loads those names and does not force a row count. It is not the USPS digits.

```bash
export DATA_DIR=/home/ubuntu/rashomon-smoke/data
export RESULTS_DIR=/home/ubuntu/rashomon-smoke/results
# one configuration
$PY /home/ubuntu/RashomonDR/code/scripts/experiment_1.py \
  --dataset USPS --method pacmap --task_type pca \
  --label_weights 0 --missing_ratio 0.9 --n_repeats 1
# reduced grid: weights 0, 0.001, 0.01, 0.1, 1, 10; tasks pca and concept; seeds 0 and 1
# then one parametric UMAP at weight 0, task pca, one seed
$PY /home/ubuntu/RashomonDR/code/scripts/experiment_1_metrics.py \
  --dataset USPS --method pacmap --task_type pca \
  --missing_ratio 0.9 --n_repeats 2 --metric_type Loss
$PY /home/ubuntu/RashomonDR/code/scripts/experiment_1_metrics.py \
  --dataset USPS --method pacmap --task_type pca \
  --missing_ratio 0.9 --n_repeats 2 --metric_type TripletPCA
# same two metric calls with --task_type concept
# refinement. This command fails on pandas 3.1.2 and exits 0 on pandas 2.2.3.
$PY /home/ubuntu/RashomonDR/code/scripts/experiment_2.py \
  --dataset USPS --method pacmap --task_type pca \
  --missing_ratio 0.9 --label_weights_cutoff 0.01 --n_repeats 2
$PY /home/ubuntu/RashomonDR/code/scripts/experiment_2_metrics.py \
  --dataset USPS --method pacmap --task_type pca --n_repeats 2 --metric_type TripletPCA
```

The concept task used the same `experiment_2.py` and `experiment_2_metrics.py` arguments with `--task_type concept`. There is no `--random_seed`. Seeds are `0 .. n_repeats-1`.

Smoke wall times, 10 December 2026: the 24 PaCMAP fits (6 weights, 2 tasks, 2 seeds) ran from 2:24 PM to 2:29 PM Pacific. The UMAP fit took the next 13 seconds. The pandas 2.2.3 refinement of both tasks, including the metrics calls, ran from 2:31 PM to 2:31 PM Pacific (under one minute).

## OpenML USPS

OpenML dataset `usps`, version 2, is 9,298 × 256 with labels stored as 1 through 10. The OpenML description says the class is represented as 1–10 and the counts match Hull's train plus test table (label 1 has the count of digit 0, label 10 the count of digit 9). `data.py` does not remap labels. The arrays were saved under `DATA_DIR` as `USPS.npy` and `USPS_labels.npy`.

```bash
export DATA_DIR=/home/ubuntu/rashomon-usps/data
export RESULTS_DIR=/home/ubuntu/rashomon-usps/results
# timing fit: pca, label weight 0, one seed. 2:33 PM to 2:37 PM Pacific.
$PY /home/ubuntu/RashomonDR/code/scripts/experiment_1.py \
  --dataset USPS --method pacmap --task_type pca \
  --label_weights 0 --missing_ratio 0.9 --n_repeats 1
```

The reduced published-data grid uses the same script with weights `0, 0.001, 0.01, 0.1`, `--n_repeats 2`, task `pca`, then `experiment_1_metrics.py` for `Loss` and `TripletPCA`, then `experiment_2.py` at cutoff `0.01`, then `experiment_2_metrics.py` for `TripletPCA` and `FastKNN`. After that slice missed the published 0.87, the same `experiment_1.py` was called again with weights `1` and `10` and `--n_repeats 1`. The logs are `logs/usps_grid.log` and `logs/usps_extra_weights.log`.

## Scoring the saved pools

`analyze_pool.py` does not train. It calls `record_loss_pacmap`, `faster_centroid_triplet_eval`, and `faster_knn_eval_series` from the upstream `evaluation.py`. Triplet PCA uses `PCA()` with the default component count, matching `experiment_1_metrics.py`.

```bash
$PY research/checkpoint17a/analyze_pool.py \
  --scripts /home/ubuntu/RashomonDR/code/scripts \
  --results /home/ubuntu/rashomon-smoke/results \
  --data-dir /home/ubuntu/rashomon-smoke/data \
  --dataset USPS --method pacmap --cutoff 0.01 \
  --out research/checkpoint17a/archive/smoke
```

## Checkpoint 17A.2

`evaluate_native_objective.py` does not train. It applies the terminal trainer formulas to the archived USPS embeddings. `rashomon_paper.py` is the manuscript's additive membership test and the Section 4.1 penalty. Neither file edits `/home/ubuntu/RashomonDR`.

```bash
$PY research/checkpoint17a/evaluate_native_objective.py \
  --archive research/checkpoint17a/archive/usps/results \
  --usps /home/ubuntu/rashomon-usps/data/USPS.npy \
  --out research/checkpoint17a/native
```

After that curve, weights 0.5 and 5.0 were specified for seed 0, task pca, to locate the rise between the archived weights 0.1, 1, and 10. Both calls of unmodified `experiment_1.py` exited 0. The log is `logs/usps_prespecified_050_5.log`. Wall time was 3:31 PM to 3:37 PM Pacific on 10 December 2026, 164 seconds and 163 seconds, pairs already cached. The new embeddings were copied into the archive and the evaluator was run again.
