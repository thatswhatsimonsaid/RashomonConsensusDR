# Geometric reliability

Checkpoint 14 pilot. One manifold (`s_curve`, n = 150, noise 0.05), five exploratory dataset seeds, and two eligible same-objective families: sklearn t-SNE with six random initializations, and a neighbor-stress objective with six initializations. Penalty and neighborhood sweeps are fit and scored separately. Their losses are not pooled, and they cannot pass the gate.

Latent coordinates score average precision and distance residuals. They do not choose candidates, epsilon, or weights.

```bash
cd redr && python3 -m unittest tests.test_reliability
cd .. && PYTHONPATH=redr python redr/scripts/run_checkpoint14.py
```

`config.yaml` states the gate and the decision rule. The runner writes `results/checkpoint14/reliability/diagnostic_gate.json`. Confirmation seeds run only after an exploratory pass. CoMDS is not called by this script. The report is `research/CHECKPOINT_14_REPORT.md`.
