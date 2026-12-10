# Checkpoint 17A.2 — USPS numerical discrepancy

Table 1 reports parametric PaCMAP triplet PCA on USPS as 0.82 before PCA alignment and 0.87 after, a difference of 0.05. The archived OpenML runs do not land on either number. This note lists the differences we can check in the paper and in the released code. It does not pick a variant because it is closer to 0.87.

The archived candidates are the ten embeddings already stored under `research/checkpoint17a/archive/usps/`. Weights 0, 0.001, 0.01, and 0.1 have seeds 0 and 1. Weights 1 and 10 have seed 0. Triplet PCA below uses the released function: class medians, and `PCA()` with every component, on the embedding as saved. `experiment_2_metrics.py` standardizes each embedding axis before scoring. Those standardized numbers are the refined scores from Checkpoint 17A and are not repeated as if they were the same metric.

## Data source and version

Appendix D cites Hull (1994) and lists USPS as 9,298 samples by 256 features, labels "Digits 0–9." The file we trained on is OpenML `usps` version 2, which has that shape. Features lie in [−1, 1]. The OpenML description says the class is stored as 1–10, and the class counts match Hull's train-plus-test table with label 1 in the role of digit 0 and label 10 in the role of digit 9. `data.py` does not remap labels. The class partition used by triplet PCA is therefore the digit partition, even though the integers are shifted. We have not shown that this file is the array the authors trained on. A request for that file is in the question list.

## Sample size, order, and scaling

The row count is 9,298, matching the table. Row order is the OpenML order. We did not shuffle before training. No per-image rescaling was applied beyond what OpenML already stores. Global min–max scaling of a matrix that already spans [−1, 1] is an affine map and does not change the triplet-PCA score of a fixed embedding. Per-feature standardization does change the PCA reference. On the same λ = 0 embeddings, the score moves from 0.852 and 0.841 (raw OpenML features) to 0.811 and 0.793 (features standardized per coordinate). The published 0.82 sits between those two references. The excess of the unaligned score over 0.82 is a property of the unscaled OpenML matrix as the PCA reference. It is not a property of the embedding coordinates alone, and standardization does not reproduce 0.82.

## PCA before the network, and the alignment target

`ParamPaCMAP` defaults to `apply_pca=True`. `fit` projects the input with `sklearn.decomposition.PCA(n_components=100)` whenever the input has more than 100 columns. USPS has 256, and `experiment_1.py` does not turn this off, so the network trains on 100 principal components. The neighbor pairs are not built in that same 100-dimensional map. `experiment_1.py` builds them with `pacmap.PaCMAP`, whose default preprocessing is `TruncatedSVD` to 100 components. The alignment target is a separate `PCA(n_components=2)` of the original 256-dimensional matrix, fit in `experiment_1.py` before `fit_transform`. Three different linear maps appear in one run: truncated SVD for the pairs, a 100-component PCA for the network input, and a 2-component PCA as the alignment target.

## Network and optimization

`experiment_1.py` builds an ANN with layer sizes `[100, 100, 100]` and ReLU activations, two output coordinates, Adam at the `ParamPaCMAP` default learning rate `1e-3`, batch size 1024, 450 epochs, and `loss_coeffs = [1, 1, 1]`. The stage weights are `pacmap_weight_schedule`: epochs 0–99 use neighbor 2, further 1, mid-near `10*(100-epoch)+0.03*epoch`; epochs 100–199 use 3, 1, 3; epochs 200–449 use 1, 1, 0. `use_ns_loader=True`, so training goes through `_train_epoch` and the loss receives the labels. The local variable `device` is set from CUDA availability and is not passed into the constructor. On this machine CUDA is absent, so training ran on CPU. The paper's machine had an A5000. The constructor's `num_workers=12` was left as written; this machine has 4 cores.

## Alignment weight and the zero target on the refit

Candidate generation passes the requested label weight and, for the PCA task, the 2-component PCA embedding as the supervision array. The refit in `experiment_2.py` sets `label_weight=0` and passes `np.zeros((n, 2), dtype=np.int64)` instead of that PCA embedding. Inside `PaCMAPLoss.forward`, the PCA branch adds `label_weight * mean((cosine - 1)^2)`. At weight 0 the product is 0 whenever the cosine is finite. On PyTorch 2.15, `cosine_similarity` of a vector with an exact zero vector is 0, so `0 * (0 - 1)^2` is 0. The zero supervision array does not change the scalar loss at weight 0 on this version of PyTorch. The refit therefore does not continue the PCA alignment. It also does not receive the PCA coordinates at all, so a nonzero weight in that call would align toward the origin rather than toward PCA. The released call uses weight 0, so that second effect is multiplied away.

For the concept task the same script passes the full label vector, not the 10% observed labels used during candidate generation. That path was not part of the USPS PCA comparison.

## Pairs

Nonparametric PaCMAP wrote 10 neighbors, 5 mid-near pairs, and 20 further pairs per point. `FastRegressionNSDataloader.__next__` uses the saved neighbor and mid-near indices and replaces the further indices with `torch.randint` on every batch, which may include a point itself. The further-pair file is saved and is not what the training step consumes. The native-loss evaluation reports both the saved further pairs and one frozen random draw, and says which is which.

## Seeds, the metric, and aggregation

Seeds are `0 .. n_repeats-1` after seeding Python, NumPy, and PyTorch. The archive has two seeds at the small weights and one seed at weights 1 and 10. The paper's pool is five seeds. `experiment_1_metrics_summarization.py` would average the five and compare index 0 (λ = 0) with the cutoff index. Table 1 does not say whether "before" and "after" are those two weights, the λ = 0.1 picture in the Figure 3 caption (that caption is MNIST), a selected seed, or a mean. We report every seed we have.

On the raw OpenML reference, triplet PCA is:

| λ | seed 0 | seed 1 |
| --- | --- | --- |
| 0 | 0.852 | 0.841 |
| 0.001 | 0.858 | 0.858 |
| 0.01 | 0.856 | 0.851 |
| 0.1 | 0.827 | 0.836 |
| 0.5 | 0.841 | — |
| 1 | 0.858 | — |
| 5 | 0.853 | — |
| 10 | 0.840 | — |

Weights 0.5 and 5 were added after the native-loss curve on the first ten embeddings showed a rise somewhere between 0.1 and 10. They were specified before those two fits ran. Both finished, and neither triplet score is 0.87. The weight-5 embedding has a triplet score of 0.853 while its terminal training objective is already 19% above the minimum, so a high triplet score is not evidence that the embedding is still in the loss plateau.

Both unaligned seeds sit above 0.82. The weight-0.1 embeddings, which match the λ named in the Figure 3 caption, sit below the unaligned scores. None of these cells is 0.87. Two-component PCA and class-mean variants from Checkpoint 17A moved the weight-0 scores by about 0.01 and did not produce 0.82 or 0.87. Per-feature standardization of the reference moves the unaligned scores to about 0.81 and 0.79, which is the other side of 0.82 and still not 0.87.

## Scoring every refit against the last seed's graph

`experiment_2.py` builds or loads a 50-neighbor graph inside a loop over seeds and leaves `large_NN_graph` bound to the last iteration. The scoring loop then uses that variable for every seed. On the archived USPS graphs, 99.07% of rows are identical and the graphs are not equal. Replacing the last seed's graph with seed 0's graph, and repeating the released score on the six cutoff embeddings, changes 21 of the 92,980 selected edges. The Jaccard similarity of the two selected edge sets is 0.9995. The bug is real. On this pool its effect on the selected graph is small, and it does not account for a triplet-PCA gap of 0.05. The diagnostic that recomputed the two edge sets is `evaluate_native_objective.py`. It does not modify `experiment_2.py`.

## What would still move the published numbers

A different USPS file or a different per-feature scaling can move the triplet score by more than the seed-to-seed range, as the standardization check shows. Five seeds instead of two could move a mean, but both seeds we have are tightly above 0.84 on the raw reference, so the missing seeds would have to sit far from these two to average to 0.82. Which λ is "after" is not stated. The native-loss curve in the companion note shows that λ = 0.1 is still on the flat part of the training objective, so a loss-based Rashomon set would still contain embeddings whose triplet score is lower than the unaligned score. That is a property of these candidates. It is not a reconstruction of Table 1.
