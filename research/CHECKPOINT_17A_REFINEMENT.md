# Checkpoint 17A — Common-knowledge refinement

The implementation that was executed is unmodified `experiment_2.py` from RashomonDR `0ab277d`. REDR `common_knowledge.py` was not used.

## The unpatched script fails on pandas 3

At 2:29 PM Pacific on 10 December 2026, `experiment_2.py --dataset USPS --method pacmap --task_type pca --missing_ratio 0.9 --label_weights_cutoff 0.01 --n_repeats 2` was run against the smoke pool with pandas 3.1.2. It built both 50-NN graphs and then raised:

```text
File "experiment_2.py", line 95, in <module>
    top_arr = df_top[['x', 'y']].to_numpy()
KeyError: "['x'] not in index"
```

`DataFrameGroupBy.apply` in pandas 3 excludes the grouping column. The lambda returns `nsmallest` without column `x`, and the next line cannot index it. The concept task failed the same way. `experiment_2_metrics.py` then failed because the refined embedding file had not been written. The log is `research/checkpoint17a/logs/exp2_pandas31.log`.

The script was not edited. pandas was pinned to 2.2.3, which still includes the grouping column and warns that the behavior is deprecated. The same command then exited 0 for both tasks. That rerun is the refinement reported below. It is the authors' source on an older pandas, not a rewritten scorer.

## Which embeddings enter

The scoring loop lists every `.npy` in `embeddings/{dataset}/{method}/{task}` and keeps a file when `float(filename.split("_")[0]) <= label_weights_cutoff`. The cutoff used was the script default, 0.01. Missing ratio is not a filter. It is copied into the output name.

On the smoke pool the files that enter each task are the six embeddings with weights 0, 0.001, and 0.01 and seeds 0 and 1. The weights 0.1, 1, and 10 are excluded even though their recorded pair sums are smaller. There is no ε on a loss and no soft-Jaccard test.

## Ambient edges

For each seed the script fits `pacmap.PaCMAP(n_neighbors=50, random_state=seed)` and stores `pair_neighbors`. On the smoke data both graphs have shape `(20000, 2)`, which is 400 points times 50 neighbors, and the two arrays are identical. The first loop overwrites `large_NN_graph`, and the scoring loop reads that name, so every repeat is scored against the graph left by the last seed. Here the last seed's graph equals the first seed's graph, so the overwrite did not change the edges. The control flow is still "use whatever the last iteration stored." A dataset on which `random_state` changes the 50-NN would bind every refit to that last graph.

The edges are PaCMAP's neighbor pairs, not a Euclidean kNN built by scikit-learn. Distances on those edges are `||Y_i - Y_j||_2` in the low-dimensional embedding. They are not divided by an embedding scale.

On OpenML USPS the two 50-NN graphs have shape `(464900, 2)`, which is 9,298 points times 50. They are not equal. The fraction of identical rows is 0.9907, so about 0.93% of the rows differ. Both refits were scored against the graph left by seed 1.

## The score that is actually computed

For the embeddings under the cutoff, stacked into a matrix of edge distances:

- dispersion is `1.4826 * MAD` about the per-edge median, not Equation (2);
- the location term is the per-edge median when that median exceeds the median of all distances, and the per-edge maximum otherwise;
- both terms are min-max normalized across edges and added;
- there is no penalty λ, no calibration split, and no test split.

PaCMAP then keeps the 10 lowest scores for each source index. Those 10 replace the training neighborhood. They are not added to the original graph. `utils.data.generate_pair(..., n_neighbors=10, n_MN=5, n_FP=20, pair_neighbors=top_arr)` rebuilds mid-near and further pairs from the selected edges.

## How the refit is trained

The new `ParamPaCMAP` uses `label_weight=0`, `num_workers=12`, and `seed=random_seed`. For `task_type="pca"` the supervision argument is `np.zeros((n, 2), dtype=np.int64)`, not the PCA embedding that `experiment_1.py` trained against. For `task_type="concept"` the supervision argument is the full label vector, not the 10% observed labels saved during generation. The score is recomputed from scratch on every seed, then one model is fit.

The script writes:

- `common_knowledge_embeddings/USPS_pacmap_{task}_0.9_{seed}.npy`
- a CSV of the edge scores
- a scatter plot
- a `.pth` of `model.model`

`experiment_2_metrics.py` standardizes the refined embedding and writes triplet PCA and the kNN series. On the smoke stand-in the refined triplet-PCA scores are 0.467 and 0.400 for PCA (seeds 0 and 1) and 0.467 and 0.333 for concept. The unrefined weight-0 embeddings scored 0.800 and 0.600. kNN accuracy stays 1.0. This stand-in does not reproduce Figure 5. The refined embedding is a real output of the authors' script, and on these blobs the authors' own triplet-PCA number went down.

## Contrastive path, not executed as a refit

`experiment_2.py` has branches for `umap`, `negtsne`, `infonce`, and `ncvis`. Each builds a CSR matrix of ones on the 30 lowest-score edges per source and calls `CNE.fit_transform(..., graph=adj, label_weights=0, task_type="")`. In `CNE.fit`, a non-string graph is assigned to `neighbor_mat` and the annoy/pykeops kNN is not built. The passed graph is not symmetrized. Alignment is off. Those branches were read and were not run. The one UMAP candidate was a generation check only.
