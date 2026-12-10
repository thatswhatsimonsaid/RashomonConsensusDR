# Checkpoint 17A.2 — Status

The published USPS parametric PaCMAP numbers, 0.82 before PCA alignment and 0.87 after, are still not reproduced. This checkpoint adds the training objective, a direct comparison of that objective with the released weight cutoff, and a shorter list of what is actually blocking a faithful run. It stops here. Checkpoint 17B, CoMDS, and any combined framework are not started.

## What is now established

- Appendix E tells the reader to keep the low-loss plateau of L_DR. The released `experiment_2.py` keeps files whose alignment weight is at most 0.01. `cutoff_template.csv` stores 0.01 in every row it has. The visualization script can plot a recorder curve and does not turn that curve into the cutoff. Whether the authors chose 0.01 by eye is a plausible reading of Appendix E, and an unfinished template is another. The repository does not contain the curves, the embeddings, or `cutoff.csv`.
- On the twelve USPS embeddings, the terminal trainer objective (neighbor weight 1, further weight 1, mid-near weight 0) is flat from weight 0 through 0.1, within a seed gap of 0.014, and is clearly up at weights 1, 5, and 10. The minimum is 1.8821 at weight 0, seed 1. The weight cutoff drops weight 0.1, whose gaps are 0.010 and 0.011. The cutoff is inside the plateau, not on its edge.
- The PCA-task refit passes a zero supervision array at alignment weight 0. On PyTorch 2.15 that term contributes 0. The refit does not keep aligning to PCA.
- Scoring every refit against the last seed's 50-neighbor graph changes 21 of 92,980 selected edges on this pool (Jaccard 0.9995). The bug is in the script. It does not explain a triplet gap of 0.05.
- The unaligned triplet scores 0.852 and 0.841 exceed 0.82 on the raw OpenML matrix. Per-feature standardization of that matrix, with the embeddings held fixed, moves the same scores to 0.811 and 0.793. The excess over 0.82 depends on the PCA reference.

## What is still blocking a reproduction of the paper

- The USPS array and any scaling after load. OpenML version 2 matches the published shape and is not certified as the authors' file.
- Which λ, and which summary of five seeds, Table 1 calls before and after.
- The numeric rule that turns a loss curve into a cutoff, and the filled `cutoff.csv` if it differs from the template.
- Which of the trainer, the recorder, or the visualization sum is the L_DR in the figures.
- The 235-embedding pools. Producing them is a GPU job. See `CHECKPOINT_17A2_COMPUTE.md`.
- The 10,000× factor for the non-PaCMAP methods: the paper says it is applied during implementation, and `experiment_1.py` does not apply it.

Questions that ask for those materials, and that we have not sent, are in `CHECKPOINT_17A2_AUTHOR_QUESTIONS.md`.

## Where the two procedures live

RashomonDR-Code remains the unmodified repository at `0ab277d`. RashomonDR-Paper is `research/checkpoint17a/rashomon_paper.py`: Definition 3.1's additive test, with δ left as an argument, and the Section 4.1 cosine penalty. The trainer evaluation is labeled as code, because the manuscript does not write the PaCMAP algebra. Equation 5 was not given the missing constants. REDR's multiplicative ε was not applied. No new aggregator was added.
