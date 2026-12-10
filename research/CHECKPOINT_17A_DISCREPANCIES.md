# Checkpoint 17A — Unresolved discrepancies and blockers

These are differences between the paper, the released code, and what this machine could run. None of them was closed by editing the upstream tree.

## Paper versus released code

1. Definition 3.1 is an additive tolerance δ on `L_DR`. Appendix E says the authors keep the low-loss plateau of the curve against λ. `experiment_1.py` does not compute a loss. `experiment_2.py` keeps a file when the first token of its name is at most `--label_weights_cutoff` (default 0.01). `cutoff_template.csv` stores label weights. Its task column says `axis`. The training argument is `concept`.

2. Definition 3.2, the graph Rashomon set, is not the membership rule. Soft Jaccard is an evaluation in `experiment_1_metrics.py`.

3. Equation 5 and Appendix B Algorithms 1 and 2 use a calibration set, a test set, a root-mean-square scale, a penalty λ, and either average rank or mean score. `experiment_2.py` pools every file under the label-weight cutoff, uses `1.4826 * MAD`, min-max normalizes a median-or-max term and that MAD, and adds them. There is no calibration split and no penalty λ.

4. Appendix E says non-PaCMAP label weights are multiplied by 10,000 during implementation. `experiment_1.py` stores the weight it was given. `experiment_1_metrics.py` multiplies only when it looks a file up. A caller who passes the paper's unscaled weight to a contrastive method writes a file the metrics script will not find.

5. Appendix C.2 defines triplet PCA with class means. `faster_centroid_triplet_eval` uses `np.median`. The metrics script fits `PCA()` with the default number of components, not a two-dimensional PCA.

6. The PCA refit in `experiment_2.py` passes a zero array of shape `(n, 2)` as the supervision target. Generation passed the actual two-dimensional PCA embedding. The concept refit passes every label. Generation hid 90% of them.

7. The 50-NN used for scoring is whichever graph the first loop left in `large_NN_graph`. That is the last seed. On the smoke stand-in the two seeds produced identical graphs, so the overwrite was harmless there. The control flow remains.

8. PaCMAP keeps 10 edges per point. The other methods keep 30. `CNE` defaults to `k=15`. Appendix E says `k` is the method default and gives 10 for parametric PaCMAP.

9. `experiment_2_metrics.py` defaults `--task_type` to `axis` and hardcodes missing ratio 0.9 in the filename. `experiment_2.py` defaults the task to `concept`. A default pair of invocations does not find the file.

10. Dataset names in `data.py` do not match the README list removed at `bf2d0fe`. The loader has `human_cortex_version3`, `seurat_new`, `neurips2021_total`, and `fico`. The removed README list had `stuart` and `human_cortex`. 20 Newsgroups is loadable and is not in Table 2. No array is in the repository. The README says to request the files.

11. The commit history after the code upload is two README edits. There is no upstream fix for the items above. The previously pinned commit is the current tip.

## Code versus this machine

12. Python 3.12 cannot install the pinned torch 2.0 and lightning 2.0. The runs used torch 2.15.0+cpu and lightning 2.6.6.

13. pandas 3.1.2 makes unmodified `experiment_2.py` raise `KeyError: ['x']`. pandas 2.2.3 runs it. The failure log is kept. The source was not patched.

14. `scanpy` is imported by the PaCMAP data utility and is not in the README install line. `pykeops` is a contrastive-ne dependency and was not installed. The CPU path uses annoy. Both choices are recorded. Neither edits the source.

15. `num_workers=12` on 4 cores did not prevent the smoke grid or the first USPS fit from finishing. It was not reduced.

## What was not reproduced

16. Table 1's USPS PaCMAP cell was not reproduced. OpenML USPS, parametric PaCMAP, the authors' triplet-PCA function, weights 0 and 0.1, two seeds: 0.852 and 0.841 before, 0.827 and 0.836 after. The paper says 0.82 and 0.87. Weight 1 scores 0.858 and weight 10 scores 0.840, still short of 0.87, and weight 0.1 moves the score down. Two-component PCA and class means do not close the gap. The full 47-by-5 grid was not run. One USPS fit took about 3.5 minutes; USPS PaCMAP PCA alone at the paper's grid is on the order of 14 hours on this CPU before the other methods and datasets. Figure 5's bars are not printed in the paper. The refined kNN accuracy rose by about 0.003. The refined triplet PCA fell.

17. The smoke stand-in must not be quoted as USPS. Its kNN scores are saturated and its refined triplet-PCA scores went down.

18. Alternative aggregation, including CoMDS, was not run. Checkpoint 17A stops before any new REDR comparison.
