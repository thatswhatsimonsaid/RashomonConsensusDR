# Observation noise

Checkpoint 11 pilot. One manifold (`s_curve`), one objective (parametric UMAP, 15 neighbors, alignment weight 0, 200 epochs), five paired replications, five noise levels, 25 optimization seeds.

The noise scale is the root-mean-square of the centered clean coordinates. σ = 0 leaves the clean point cloud unchanged. Latent arc and height are stored for evaluation and are not passed to the trainer.

```bash
PYTHONPATH=redr python redr/scripts/run_observation_noise.py --stage prepare
PYTHONPATH=redr python redr/scripts/run_observation_noise.py --stage train --workers 3
PYTHONPATH=redr python redr/scripts/run_observation_noise.py --stage score
PYTHONPATH=redr python redr/scripts/run_observation_noise.py --stage summarize
PYTHONPATH=redr python redr/scripts/run_observation_noise.py --stage lambda
```

`config.yaml` was frozen before the pilot scores. Consensus runs only when `diagnostic_gate.json` sets `run_consensus` to true. The audit is `research/CHECKPOINT_11_AUDIT.md`.
