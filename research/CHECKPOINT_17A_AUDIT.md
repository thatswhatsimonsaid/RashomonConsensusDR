# Checkpoint 17A — Audit of Checkpoints 1–16

The historical reports were not edited. This note classifies each checkpoint's stated conclusion against Sun, Huang, Parikh, and Rudin as released at `0ab277d`.

The classes are:

1. Still supported as originally stated.
2. Supported only for the REDR approximation or the candidate pool that was tested.
3. Requiring experimental revalidation.
4. Unsupported as a conclusion about Sun et al.'s original method.

A checkpoint can carry a class 2 conclusion about its own pool and a class 4 reading if that conclusion is quoted as a fact about the paper. The class in the table is the class of the conclusion the report actually states. A second class is listed when a reader could take the same paragraph as a claim about the paper.

| Checkpoint | Stated conclusion | Class | Why |
| --- | --- | --- | --- |
| 1 | On Iris, Swiss roll, and a 200-point MNIST subset, a relative loss gate does not consistently beat unrestricted CoMDS or one embedding per method. The pools are not exhaustive Rashomon sets. | 2 | The generator was a short λ list and a probe loss that is not `record_loss_*` and not the training objective. Common knowledge was an adapted refit, not `experiment_2.py`. The report already limits the claim to those pools. It is not a result about Definition 3.1. |
| 2 | A relative band on a reference that excludes the alignment penalty, on Iris and one S-curve, keeps or drops embeddings as that reference says. | 2 | Training used the vendored parametric models and a reduced λ grid. Membership was REDR's multiplicative ε, grouped by method. Sun's paper uses an additive δ on `L_DR`. Sun's code uses a label-weight cutoff. Those are different sets. |
| 3 | On five S-curve replications, uniform LoCoMDS at relative ε = 0.05 does not recover the surface better than the full pool. | 2 | The pool is three λ values and three methods. Common knowledge is the Checkpoint 1 adaptation. The negative result stands for that design. It does not say what `experiment_2.py` would do on the S-curve. |
| 4 | CoMDS of views trained on different latent blocks can keep both directions. A within-method loss band is not the source of that gain. Procrustes averaging does not keep both directions. | 1 | The views are planted. The conclusion does not depend on Sun's generator, Sun's scorer, or the nearest-neighbor helper. It remains a statement about that design. |
| 5 | On the manifolds and rules that were tried, no automatic Rashomon ensemble beat both unrestricted CoMDS and the non-Rashomon baselines. | 2 | The sentence is about those pilots. The report's description of Sun's set as "within δ of the best" matches Definition 3.1 and does not match the released cutoff. That descriptive clause is class 4 if it is read as an account of the code. |
| 6 | A short parametric grid and a partial An and Tang simulation do not support a Rashomon restriction as an improvement for CoMDS or LoCoMDS. | 2 | The report states the deviation: seeds `{0, 1}`, λ `{0, 1, 5}`, CNE 50 epochs, PaCMAP 200 epochs, against the paper's 235 embeddings and the script's 450 PaCMAP epochs. The recommendation to pause was about that pilot. |
| 7 | A relative within-method band helps when bad draws sit inside every method and the score tracks geometric error, and it hurts when one method is homogeneously wrong. | 1 | The embeddings are perturbations of a square, not Sun's parametric fits. The mechanism is about the relative band on those draws. It is not a mechanism of `experiment_2.py`. |
| 8 | Three seeds of one fixed objective have native-loss spans of at most 2.2%, so a 5% relative band keeps every embedding and the Rashomon CoMDS fit equals the unrestricted fit. | 2 | True of that native loss and those seeds. Sun's released membership does not use this band. An alignment sweep, which is how the paper builds the pool, was a side slice at weight 5, not the 47-value grid. |
| 9 | Cross-objective candidates disagree more than seeds of one objective and do not preserve different intrinsic directions. The band removes at most a couple of seeds and the consensus does not improve. | 2 | The objectives are neighbor counts and the negative-t-SNE spectrum inside the REDR reference. They are not Sun's λ grid, and the band is not Sun's cutoff. |
| 10 | Stored pools do not contain an observable that predicts when consensus beats the selectable embedding. Recommendation: no further simulation of that question. | 2 | The reanalysis did not refit Sun's pipeline. The no-go is about those stored REDR pools. |
| 11 | Observation noise increases Procrustes scatter of 25 parametric UMAP restarts and lowers balanced triplet accuracy. A matched-budget alignment sweep does not produce complementary embeddings. The consensus gate stayed closed. | 2 for the noise result. 4 for the clause that calls the sweep Sun's procedure | The noise pool is random restarts of one objective. Sun's generator is a 47-value alignment sweep of parametric models, and the released set is a label-weight cutoff. The sweep in the report is not that generator. |
| 12 | Neighborhood support on the Checkpoint 11 pools does not identify latent neighbors better than the observation graph. | 3 | Those neighborhood numbers used the nearest-neighbor helper Checkpoint 16 corrected. They were not recomputed. Separately, the pools are not Sun's candidates, so the sentence is not a result about the paper even after a rescore. |
| 13 | Exchangeable restarts of one objective do not create the bracketing or the axial views that make aggregation help. Stop adding ε grids on that basis. | 1 for the identities. 4 if the stop is read as a verdict on Sun's refinement | The proofs do not use the broken helper. They also do not describe Equation 5, Algorithm 2, or `experiment_2.py`. Sun's experimental default is a mean score on an alignment sweep, not a relative loss band on restarts. |
| 14 | On the trained t-SNE and neighbor-stress pools, the frozen reliability gate has no passes. A 5% band does not supply a ranking the unrestricted pool lacks. | 2 | Checkpoint 16 recomputed the gate after the helper fix and the decision stayed. The statistic under the gate is not Equation 5 and not `experiment_2.py`. The candidates are not Sun's λ sweep. |
| 15 | The ε-Rashomon set states which of its own edges are shared, contested, or absent. That is not a new consensus method, and Sun et al. already extract persistent neighbors. | 2 for the trichotomy on the pools that were scored. 1 for the citation that the paper proposes persistent-neighbor extraction | The three scores compared in the report were reimplemented in REDR. They were not produced by running `experiment_2.py`. The citation that the paper proposes the extraction is accurate. The citation does not say the released function is Equation 5. It is not. |
| 16 | Correcting the nearest-neighbor index moves the Checkpoint 14 numbers and leaves the gate at zero passes. | 2 | The decision is about the REDR gate on the stored embeddings and the stress refit. It does not claim those embeddings are Sun's Rashomon set. |

## What this changes

Checkpoints 4, 7, and the mathematical identities in Checkpoint 13 do not depend on reproducing Sun's scripts. They stand.

Every conclusion that a relative ε band, a restart pool, or the REDR common-knowledge approximation does or does not help is a conclusion about that approximation. It is not evidence about Definition 3.1, about Appendix E's loss plateau, or about the embedding `experiment_2.py` writes.

No checkpoint from 1 through 16 executed `experiment_1.py` or `experiment_2.py`. Checkpoint 6 is the one that states the 235-embedding protocol and then runs a smaller grid on purpose. That smaller grid remains what it was: a pilot, not a replication.
