# Planted complementary views

Hypothesis. CoMDS of views that each preserve a different latent axis beats the single view chosen by an unsupervised structural loss.

Data. A latent square or rectangle, \(n = 200\), noise 0.05, 8 nuisance coordinates. Conditions `square`, `long`, `stretched`, and `square_hidden`, four replications each. Seed offsets 4000, 4100, 4300, and 4200. These views are planted. They are not UMAP or t-SNE.

Tolerance. \(\epsilon = 0.05\) on multiscale neighborhood preservation at \(k \in \{5, 15, 30\}\).

Aggregation. Procrustes, CoMDS, and LoCoMDS under the rules in `redr/redr/complementary.py`: all views, method-specific band, pooled band, best single structural loss, and the specialist views.

Metrics. Balanced and isometric intrinsic triplets, per-axis triplets, trustworthiness. 3000 triplets. Latent coordinates are evaluation-only.

Command.

```bash
PYTHONPATH=redr python redr/scripts/run_complementary.py \
  --config experiments/study8_complementary/config.yaml --condition square --reps 0,1,2,3 --stage all
```

Repeat with `--condition long`, `stretched`, and `square_hidden`.

Output. `results/checkpoint4/complementary/`.
