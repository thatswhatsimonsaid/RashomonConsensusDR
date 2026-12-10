# Checkpoint 17A.2 — Appendix E and candidate selection

This note separates what the manuscript says, what the released repository contains, and what we do not know. It does not treat the absence of a loss filter inside `experiment_2.py` as evidence that the authors never computed a native loss.

## What the manuscript says

Section 6 says the Rashomon set for each method and task is 235 embeddings: 5 seeds at each of 47 alignment weights. The authors then "analyze the loss curves corresponding to varying λ values and establish a cutoff threshold." Embeddings inside that threshold are kept. Appendix E repeats the construction and defines the threshold as the point where L_DR shows a statistically significant increase over the minimum, "measured by a consistent gap between the stable region and the rising region of the loss curve." Embeddings on the low-loss plateau are kept.

Appendix E also says that, for every method other than parametric PaCMAP, the label weight is multiplied by 10,000 "during implementation." The 47 weights are listed. Concept alignment uses 10% labeled points. The common-knowledge step then builds a 50-nearest-neighbor graph and keeps k edges per point, with k equal to the method default (k = 10 for parametric PaCMAP). The hardware line is a Xeon Gold 5317 and an NVIDIA A5000 with 128 GB of memory.

Appendix H describes L_DR against the concept-alignment weight on MNIST parametric PaCMAP, at several missingness ratios. The figures are qualitative. The HTML of the paper does not contain a numeric loss table.

Definition 3.1 is an additive tolerance: L_DR(θ) ≤ L_DR(θ*) + δ. The manuscript does not give a numeric δ.

## What the released repository contains

The tree at commit `0ab277d` has the experiment scripts, `cutoff_template.csv`, and no embedding arrays, no per-weight loss arrays, and no file named `cutoff.csv`. `gh release list` on `williamsyy/RashomonDR` returned no releases. The README says datasets are available on request. We did not find a public archive of the 235-embedding pools or of the loss curves in Appendix H.

`cutoff_template.csv` has columns `method`, `dataset`, `task`, `cutoff`. Every filled value is `0.01`. The rows that exist are parametric PaCMAP on MNIST, FMNIST, USPS, and COIL-20, plus UMAP, InfoNCE, Neg-t-SNE, and NCVis on MNIST only. USPS PaCMAP has a `pca` row and no concept row. The task string in the file is `axis`. The training argument is `concept`.

`experiment_1_metrics_summarization.py` and `experiment_2_comparison.py` read `cutoff.csv`, which is not in the repository, and they index metric arrays at λ = 0 and at the cutoff weight. They do not compute a loss threshold. `experiment_2.py` keeps a file when the first token of its name is at most `--label_weights_cutoff` (default 0.01). That comparison is on the alignment weight, not on a loss.

`experiment_1_metrics_visualizations.py` does load the post-hoc PaCMAP recorder and plots `sum(NN) + sum(FP)` against λ on a log axis. The mid-near term is omitted. That plot is the released script's picture of a loss curve. Nothing in the released scripts searches that curve for a plateau or writes the result into `cutoff.csv`.

`experiment_1.py` does not multiply non-PaCMAP weights by 10,000. `experiment_1_metrics.py` multiplies the lookup weight by 10,000 when the method is not PaCMAP, so the metrics script and the training script agree only if the caller already passed the scaled weight at training time. Appendix E's phrase "during implementation" does not say which of those two places applies the factor.

## Confirmed facts

- The manuscript's membership rule is a plateau of L_DR, described as a statistically significant rise, and Definition 3.1 writes that rule as an additive δ.
- The released membership test that `experiment_2.py` executes is a cutoff on the alignment weight.
- The released template stores that cutoff as 0.01 for every row it contains. The schema can vary by method, dataset, and task. The filled numbers do not.
- The template is incomplete relative to Appendix D: most dataset and method combinations are absent, and USPS concept alignment has no row.
- The visualization script can draw a PaCMAP recorder curve. The summarization script never thresholds it.
- No candidate embeddings, intermediate losses, or filled `cutoff.csv` are in the public Git tree at `0ab277d`, and that repository has no GitHub releases.
- The scripts expect `DATA_DIR` arrays named `{dataset}.npy` and `{dataset}_labels.npy`, and `RESULTS_DIR` for outputs. They do not read an extra metadata file. Pair files are created by `experiment_1.py` itself.

## Plausible explanations, not established

- The authors inspected recorder curves, saw a rise after 0.01, and typed 0.01 into a cutoff file that was not committed. Appendix E's prose matches that workflow. The uniform template is also what a stub looks like if 0.01 was a placeholder. Both readings fit the files. Neither is confirmed.
- A loss evaluation may have lived in a notebook or a script that was not uploaded. The visualization script is evidence that some post-hoc loss was computed in the released pipeline. It is not evidence about an unreleased script, and it is not evidence that no such script existed.
- The 10,000× factor may have been applied by the person launching the jobs rather than by `experiment_1.py`. The metrics script's rescaling is consistent with that habit. We cannot see the command lines they used.

## What this checkpoint does not assume

The lack of an `if loss < threshold` statement in `experiment_2.py` does not show that native losses were never evaluated. The manuscript says they were evaluated. The released visualization script evaluates a recorder. The missing piece is the step that turns a curve into the number 0.01, and that step is not in the repository.
