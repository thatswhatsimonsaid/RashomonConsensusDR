# Errata

The historical checkpoint reports keep the numbers they reported. This note says which of those numbers were computed with a nearest-neighbor helper that, on scikit-learn 1.9.1, returned neighbors 2 through \(k+1\) instead of neighbors 1 through \(k\). The audit, the corrected helper, and the paired recomputation are in [`CHECKPOINT_16_BUG_AUDIT.md`](CHECKPOINT_16_BUG_AUDIT.md).

Checkpoint 14's diagnostic gate was recomputed on the stored embeddings with the corrected neighborhoods. It still records 0 passes. A matched refit of the neighbor-stress families, whose training graph used the old helper, also records 0 passes, and ε = 0.05 still keeps every penalty-0 restart. Balanced triplet accuracy, scikit-learn trustworthiness, and loss-band membership were not computed by the helper. Their stored values are unchanged.

Checkpoint 17A does not rewrite those reports. It records that Checkpoints 1–16 did not execute Sun et al.'s `experiment_1.py` and `experiment_2.py`. The classification of each checkpoint's conclusion is in [`CHECKPOINT_17A_AUDIT.md`](CHECKPOINT_17A_AUDIT.md).
