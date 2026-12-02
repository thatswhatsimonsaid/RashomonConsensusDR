# Swiss-roll geometry lock

Hypothesis. The S-curve protocol, with arc length equal to the integral of \(\sqrt{1+t^2}\), would be the Swiss-roll replication. Only the geometry lock was run. Embeddings were not trained.

Data. `generate_swiss_roll`, \(n = 400\), noise 0.05, seeds 2000–2004.

Candidates, tolerance, and aggregation match [`../study1_s_curve_replication/config.yaml`](../study1_s_curve_replication/config.yaml) and were not executed.

Command, if the study is trained later.

```bash
PYTHONPATH=redr python redr/scripts/run_intrinsic_replication.py \
  --config experiments/study1_swiss_replication/config.yaml --stage diagnose
```

Output. `results/checkpoint3/swiss_replication/`. The registry status is `diagnosed`.
