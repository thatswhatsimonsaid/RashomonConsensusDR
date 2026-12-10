# Checkpoint 17A — Paper-to-code map for Sun et al.

This note maps *The Rashomon Effect for Visualizing High-Dimensional Data* (Sun, Huang, Parikh, and Rudin, arXiv:2604.00485) onto the released repository [williamsyy/RashomonDR](https://github.com/williamsyy/RashomonDR) at commit `0ab277dd5c7d68651d9c647bf333dd1667480875`. The upstream tree was not edited. Differences below are observations, not patches.

## Source version

`0ab277d` is the tip of `main` as of 10 December 2026. The history after the code upload is documentation only:

| Commit | What changed |
| --- | --- |
| `21c25cd` | README title, before the code upload |
| `9f96a6c` | Initial upload of the implementation |
| `bf2d0fe` | README dataset paragraph |
| `0ab277d` | README arXiv URL |

`git diff --stat 9f96a6c 0ab277d` is `README.md` only (8 lines). There is no later commit that fixes training, scoring, or evaluation. The pin used by earlier REDR checkpoints is the current upstream code.

The paper's experimental hardware, Appendix E, is an Intel Xeon Gold 5317 and an NVIDIA A5000 with 128 GB of memory. The scripts select CUDA when `torch.cuda.is_available()` is true and otherwise run on CPU. GPU is what the authors used. It is not a hard requirement of the released scripts. This machine has 4 CPU cores, no GPU, and about 16 GB of RAM, so the published grid was not run. The reason and the reduced run are in the candidate-generation report.

## How a candidate is produced

`code/scripts/experiment_1.py` trains one configuration per process. The arguments are `--dataset`, `--missing_ratio` (default 0.9), `--label_weights` (default 10), `--n_repeats` (default 1), `--method`, and `--task_type` (`pca` or `concept`). There is no `--random_seed`. Seed `s` is the loop index `range(n_repeats)`. For each seed the script sets `random.seed`, `numpy.random.seed`, and `torch.manual_seed`.

The 47 alignment strengths in Appendix E are not enumerated in `experiment_1.py`. They are the lookup list in `experiment_1_metrics.py`:

`0, 0.001, …, 0.009, 0.01, …, 0.09, 0.1, …, 0.9, 1, …, 10, 20, …, 100`.

Five seeds times those 47 values is the paper's pool of 235 embeddings per method and task. Producing that pool means invoking `experiment_1.py` once per weight, with `--n_repeats 5`.

### Native objectives

The embedding itself is parametric.

- `pacmap` constructs `parampacmap.ParamPaCMAP` with a three-layer ANN of width 100, ReLU, `n_components=2`, `loss_coeffs=[1,1,1]`, `num_epochs=450`, `use_ns_loader=True`, and the PaCMAP weight schedule. The neighbor, mid-near, and further-point index arrays are not built by that model. They are loaded from a prior nonparametric `pacmap.PaCMAP(random_state=seed).fit_transform(X, save_pairs=True)` and assigned onto the parametric model with `_pairs_saved = True`. The nonparametric call uses the package default neighbor count, not 50.
- `umap`, `negtsne`, `infonce`, and `ncvis` construct `cne.CNE(..., parametric=True, optimizer="adam")` with `loss_mode` `umap`, `neg`, `infonce`, and `nce`. The script does not pass `k`, `n_epochs`, or `batch_size`. The class defaults are `k=15`. `ContrastiveEmbedding` defaults are 200 epochs and batch size `2**15`. When no graph is passed, `CNE.fit` builds a kNN graph with annoy on CPU and with pykeops on CUDA if that package imports.

The local variable `device` in `experiment_1.py` is assigned and never passed. `ParamPaCMAP` chooses CUDA itself.

### Alignment

PCA alignment (`task_type="pca"`) fits `sklearn.decomposition.PCA(n_components=2)` with no `random_state` and no scaler, then calls `fit_transform(X, X_pca)`. Concept alignment (`task_type="concept"`) hides `missing_ratio` of the labels (default 0.9, so 10% remain, matching Appendix E) by setting them to `-1` with the seed above, saves that vector, and calls `fit_transform(X, y_missing)`.

Appendix E says that for every method other than parametric PaCMAP the label weight is multiplied by 10,000 "during implementation." `experiment_1.py` does not multiply. `experiment_1_metrics.py` multiplies the *lookup* weight by 10,000 when `method != "pacmap"`, then opens `{scaled_weight}_{missing_ratio}_{seed}.npy`. A file produced by `--method umap --label_weights 0.1` is named `0.1_...` and is invisible to the metrics script, which looks for `1000.0_...`. Matching the paper's grid requires the caller to pass the already scaled weight into `experiment_1.py`.

The script saves the embedding, a scatter plot colored by the full label vector, and `torch.save(model.model, ...)`. It does not save the native loss, the PCA target, or a Rashomon-membership flag.

## What the paper calls a Rashomon set

Definition 3.1 is a loss set. A parameter is included when

`L_DR(X, F_θ) ≤ L_DR(X, F_θ*) + δ`

for an additive tolerance δ above a reference minimizer. Appendix E says the authors plot `L_DR` against λ and keep the low-loss plateau, excluding the region where the curve rises.

Definition 3.2 is a graph set: embeddings whose induced neighbor weights stay within a tolerance of a reference in the soft Jaccard sense of Definition 3.3. Section 6 uses soft Jaccard as an evaluation of alignment, not as the rule that builds the set.

The released generator does not compute either set.

`experiment_2.py` includes a saved embedding when the first token of its filename, parsed as a float, is less than or equal to `--label_weights_cutoff` (default 0.01). `cutoff_template.csv` stores those cutoffs. Its header describes the column as a label weight. Most rows are `0.01`. The template's task column says `axis`. The training script's task name is `concept`. A cutoff file cannot be applied by matching the template string to the directory name without a rename.

`experiment_1_metrics.py --metric_type Loss` is a separate pass. It calls `record_loss_pacmap` or the contrastive recorders in `evaluation.py` and saves per-point neighbor, mid-near, and further-point terms. It does not compare them with a threshold and it does not delete files. Those recorders are simplified pair scores. They are not the quantity the trainer minimized, and they are not Definition 3.1.

## Common-knowledge refinement

Section 5 and Equations (1)–(5) define, for each candidate neighbor pair, a population median distance, a root-mean-square deviation from that median, a supremum distance, and a global median. Equation (5) scores one embedding by the raw distance plus `λ σ*` when that distance is at most the global median, and by the supremum plus `λ σ*` otherwise. Appendix B then splits embeddings into a calibration set and a test set. Algorithm 1 averages ranks of that score. Algorithm 2, which the paper says is the experimental default, averages the scores and keeps the `k` lowest. The candidate neighbor set is an `m`-NN graph of the ambient data with `m > k`. Appendix E sets `m = 50` and `k = 10` for parametric PaCMAP, and says `k` is each method's default.

`experiment_2.py` does not implement that procedure.

- It builds the candidate edges with `pacmap.PaCMAP(n_neighbors=50, random_state=seed).fit`, not with a Euclidean kNN of the ambient data. The first loop saves one graph per seed and overwrites the variable `large_NN_graph`. The scoring loop uses that variable, so every repeat is scored against the last seed's 50-NN graph.
- It loads every file in the method/task directory whose filename weight is at most the cutoff. `missing_ratio` is not used to filter inputs. It is only written into the output filename. There is no loss threshold and no graph-Rashomon threshold.
- Distances are ordinary Euclidean norms of the low-dimensional difference. They are not divided by an embedding scale.
- Dispersion is `1.4826 * MAD` about the median across the loaded embeddings, not Equation (2).
- The location term is the per-edge median when that median exceeds the global median of all edge distances, and the per-edge maximum otherwise. Equation (5) branches on the individual embedding's distance and uses the raw distance on the close side. The code branches on the median and uses the median on the far side.
- Both terms are min-max normalized across edges and added. There is no penalty weight λ. There is no calibration set and no test set. The same score is recomputed from scratch on every `n_repeats` iteration, then a model is refit with `seed=random_seed`.
- PaCMAP keeps the 10 lowest scores per source index. Every other method keeps 30. The paper's "method default k" for UMAP, InfoNCE, Neg-t-SNE, and NCVis is 15 in `CNE`, not 30.
- The selected pairs replace the training neighborhood. They are not added to the original graph. For parametric PaCMAP, `utils.data.generate_pair(..., n_neighbors=10, pair_neighbors=top_arr)` rebuilds mid-near and further pairs from those edges. The refit sets `label_weight=0`. If the task is `pca`, the supervision argument is `np.zeros((n, 2), dtype=np.int64)`, not the PCA embedding used in `experiment_1.py`. If the task is `concept`, the supervision argument is the full label vector, not the 10% observed labels.
- For the four contrastive methods the selected edges become a `scipy.sparse.csr_matrix` of ones, passed as `graph=` with `label_weights=0` and `task_type=""`. `CNE.fit` assigns a non-string graph to `neighbor_mat` and does not build a kNN and does not symmetrize. Alignment is off for the refit.

`experiment_2_metrics.py` evaluates the refined embedding. It standardizes each axis to mean 0 and standard deviation 1, then computes one of centroid-triplet, random-triplet, kNN, silhouette, triplet-PCA, random-triplet-PCA, or SVM. Its default `--task_type` is `axis`, and the filename it loads hardcodes missing ratio `0.9`. A default call does not find the file `experiment_2.py` writes under `concept`.

## Evaluation metrics in the paper

Appendix C defines the reported scores. The implementations live in `evaluation.py` and are called by `experiment_1_metrics.py` and `experiment_2_metrics.py`.

| Paper object | Released entry point |
| --- | --- |
| Triplet PCA (Table 1, Figure 3) | `faster_centroid_triplet_eval` of `PCA().fit_transform(X)` (every component, not two) against the embedding. Appendix C.2 writes class means. The function uses `np.median` |
| Random triplet PCA | `random_triplet_eval`, metric name `RandomTripletPCA` |
| Soft Jaccard (Definition 3.3) | `soft_jaccard_similarity` on a fixed edge list. The metrics script, for `Jaccard`, compares every positive-λ embedding with every λ = 0 embedding and appends the similarities into one array |
| Native loss curves (Appendix H) | `record_loss_*`, saved per point, not thresholded |
| kNN accuracy, silhouette, SVM (Appendix I) | `faster_knn_eval_series`, `silhouette_score`, `faster_svm_eval` |
| Figure 5 | USPS, original parametric PaCMAP versus the common-knowledge refit, plus a five-method bar chart. No numeric table is printed in the paper for panel (c) |

Table 1 is the numeric published result that a full replication would match. USPS parametric PaCMAP triplet-PCA is 0.82 before PCA alignment and 0.87 after. The other cells are copied in the published-results report. Figure 5 has no readable numeric panel in the arXiv HTML.

## Datasets

The paper's Table 2 lists Airplane (24,141 × 3), COIL-20 (1,440 × 16,384), FICO (9,861 × 23), Fashion-MNIST (70,000 × 784), Human Cortex (43,349 × 100), Kang (13,999 × 100), Mammoth (10,000 × 3), MNIST (70,000 × 784), CBMC (67,686 × 100), Stuart (30,672 × 100), and USPS (9,298 × 256).

`data.py` does not download anything. `DATA_DIR` defaults to `./data`. MNIST and Fashion-MNIST are reshaped to 70,000 rows. COIL-20 is reshaped to 1,440 × 16,384 and the labels are decremented by 1. USPS, 20 Newsgroups, Airplane, and Kang are loaded at the stored shape. Mammoth is read from `mammoth_umap.json`. Names in the loader that do not match the README list removed at `bf2d0fe` include `human_cortex_version3`, `seurat`, `seurat_new`, `neurips2021_total`, and `fico`. 20 Newsgroups is loadable and is not in Table 2. The repository contains no arrays.

## What this checkpoint did not change

No file under `/home/ubuntu/RashomonDR` was edited. Editable installs wrote `__pycache__` and `*.egg-info` beside the packages. The REDR nearest-neighbor correction from Checkpoint 16 is untouched and was not used as a substitute for `experiment_1.py` or `experiment_2.py`. REDR `common_knowledge.py` was not called.
