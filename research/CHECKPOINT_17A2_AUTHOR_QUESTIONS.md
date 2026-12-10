# Questions for Sun, Zhong, and Rudin

We have been reproducing the Rashomon-set experiments in the paper from the public repository at commit `0ab277d`. Several pieces that the paper uses are not in that repository, and a few places where the manuscript and the scripts describe the same step differently. The questions below are the ones we cannot settle from the paper and the code. We have not written to the authors.

1. Could you share the candidate-generation commands, or the scripts if they differ from `experiment_1.py`, that produced the 235 embeddings per method and task? The same for the native-loss curves in Appendix H, including which scalar was plotted as L_DR.

2. Could you share the embedding arrays for the USPS parametric PaCMAP pool, or at least the USPS PCA-alignment run that underlies Table 1 and Figure 5? Intermediate per-weight losses would also let us compare our curve with yours.

3. Which USPS file was used, and was any scaling applied after loading? Appendix D cites Hull (1994), 9,298 × 256, digits 0–9. The OpenML version we can download stores labels as 1–10 and features in [−1, 1]. We want to know whether that is the array you trained on.

4. In Table 1, what do "before" and "after" refer to for USPS parametric PaCMAP (0.82 and 0.87)? Is "before" λ = 0, is "after" a particular λ (the Figure 3 caption uses 0.1 on MNIST), and is each cell one seed, a selected seed, or a mean over the five seeds?

5. How was the cutoff chosen from the loss curve? Appendix E describes a statistically significant rise from the minimum. `cutoff_template.csv` contains 0.01 in every row, and the scripts that draw the bar charts read a `cutoff.csv` that is not in the repository. Was 0.01 the result of that plateau rule on each dataset and method, or a single value used throughout? If the filled cutoff file differs from the template, could you share it?

6. For methods other than parametric PaCMAP, where was the factor of 10,000 applied? Appendix E says it is applied during implementation. `experiment_1.py` stores the weight it is given, and `experiment_1_metrics.py` multiplies by 10,000 only when it looks up the file.

7. Which loss is L_DR for parametric PaCMAP at evaluation time: the trainer's terminal objective (neighbor weight 1, further weight 1, mid-near weight 0, with the `NNLoss` / `FPLoss` formulas), the post-hoc recorder in `record_loss_pacmap`, or the sum of per-point neighbor and further recorder terms plotted by the visualization script? Those three are not the same function.

8. When the common-knowledge refit is run for the PCA task, `experiment_2.py` passes a zero array as the supervision and sets the alignment weight to 0. Is that the call that produced Figure 5, and was the PCA target omitted on purpose because the weight is zero?

9. `experiment_2.py` scores every repeat against the 50-neighbor graph left over from the last seed. Was that the intended graph, or should each repeat use its own graph?

10. Appendix C's triplet score and the released `faster_centroid_triplet_eval` differ in whether the class location is a mean or a median, and `experiment_2_metrics.py` standardizes the embedding before scoring while `experiment_1_metrics.py` does not. Which of these was used for Table 1?

We would use any of these materials only to compare our runs with the published ones. We are not asking for a change to the paper.
