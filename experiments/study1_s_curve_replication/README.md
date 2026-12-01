# S-curve replication

Hypothesis. Once both intrinsic axes count, a 5% native-loss band does not beat the full pool on the balanced triplet.

Data. S-curve from `generate_s_curve`, \(n = 400\), noise 0.05, data seeds 1000–1004. Five replications.

Candidates. Parametric UMAP, InfoNCE, and PaCMAP. Training seeds 0, 1, 2. Alignment weights 0, 1, and 5. CNE 200 epochs, PaCMAP 450. Neighborhood size 15.

Tolerance. \(\epsilon = 0.05\) inside each method, scale \(\max(|L^\star|, 10^{-8})\).

Aggregation. CoMDS and LoCoMDS of the band and of the full pool, plus matched-size and random-one baselines.

Metrics. Balanced intrinsic triplet is primary. Isometric triplet, arc triplet, and height triplet are reported. Evaluation seed offset 5000, 4000 triplets.

Command.

```bash
PYTHONPATH=redr python redr/scripts/run_intrinsic_replication.py \
  --config experiments/study1_s_curve_replication/config.yaml --reps 0,1,2,3,4 --stage all
```

Output. `results/checkpoint3/s_curve_replication/`. `generate_sbatch_arrays.py` writes a SLURM script. No array was submitted.
