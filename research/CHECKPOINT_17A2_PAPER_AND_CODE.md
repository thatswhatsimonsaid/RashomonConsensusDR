# Checkpoint 17A.2 — RashomonDR-Code and RashomonDR-Paper

Two procedures stay labeled and separate.

**RashomonDR-Code** is the public repository at `0ab277d`, unmodified. Candidate generation is `experiment_1.py`. Membership in the released pipeline is the label-weight cutoff in `experiment_2.py`. The edge score in that script is the released score. We did not edit those files. Diagnostics that recompute a piece of that score say so in the script docstring.

**RashomonDR-Paper** is `research/checkpoint17a/rashomon_paper.py`. It contains only the two pieces the manuscript states as formulas without a free numeric choice:

- Definition 3.1, `additive_member(loss, minimum_loss, tolerance)`. The tolerance is the caller’s δ. The function does not choose one.
- Section 4.1, `alignment_penalty(embedding, reference, pairs)`, the expected squared gap between 1 and the cosine, before multiplication by λ. The caller supplies the pairs.

The native training objective evaluated in `evaluate_native_objective.py` is the released trainer at the terminal stage. It is a Code quantity. The paper names L_DR and excludes the alignment term from it, and it does not write the PaCMAP algebra, so we do not relabel the trainer formula as a manuscript formula.

## Kept distinct on purpose

- The paper’s additive δ and REDR’s historical multiplicative ε are different membership rules. This checkpoint does not apply ε to the Sun pool.
- Equation 5, Appendix B, and the score inside `experiment_2.py` are three different edge scores. Equation 5 needs a calibration split, a test split, and a penalty weight λ that the manuscript does not set to a number. Appendix B is the algorithm that uses that score. `experiment_2.py` uses a robust spread and a location term on raw Euclidean distances, with no split and no λ, and it keeps 10 edges per point for PaCMAP. We did not implement a fourth score and we did not fill in the missing constants of Equation 5.

## Ambiguities we did not resolve by picking the better number

- δ has no numeric value. Appendix E describes a rise that is “statistically significant” and a gap between a stable region and a rising region. It does not give a test, a significance level, or a gap size.
- L_DR for parametric PaCMAP is not written out. The trainer, the post-hoc recorder, and the visualization script’s sum of per-point neighbor and further terms are three different functions. We evaluate the trainer and we say that the paper’s symbol might mean one of the others.
- The trainer’s further pairs are resampled every batch. A comparable evaluation needs a frozen pair set. We use the seed-0 pair files as the common reference and also report the seed-matched files and one frozen random further-pair draw. The paper does not say which of those is the evaluation convention.
- Table 1 does not say which λ, or which function of the five seeds, is “before” and “after.”
- Triplet PCA in Appendix C is described with class means. The released function uses medians. The candidate metric does not standardize the embedding. The refined metric does. We score candidates with the candidate function and we report the reference-scaling check separately.
- The 10,000× factor for non-PaCMAP methods is described as part of the implementation and is not applied inside `experiment_1.py`.

No alternative aggregation method was added.
