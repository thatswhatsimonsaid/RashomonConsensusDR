# Checkpoint 11 audit

Written before the observation-noise fits. The pilot does not change this account.

## How the RashomonDR paper defines the loss-based set

Sun, Huang, Parikh, and Rudin (arXiv:2604.00485), Definition 3.1, use an additive tolerance. A parameter θ is in the loss Rashomon set when

L_DR(X, F_θ) ≤ L_DR(X, F_θ*) + δ.

δ is an absolute gap on the DR loss. It is not a fraction of L*. The paper also defines a graph version (Definitions 3.2 and 3.3) from a soft Jaccard of weighted neighbor matrices. Section 6 says the two views behave similarly when the candidate pool is already low-loss. The graph view is not the membership rule in our Checkpoints 2–10, and it is not the rule in this pilot.

## How the authors obtain a large collection

Appendix E and the experimental section construct 235 embeddings per task: 5 random seeds times 47 alignment weights. The listed weights are

{0, 0.001, …, 0.009, 0.01, 0.02, …, 0.1, 0.2, …, 1, 2, …, 100}

for λ_PCA and λ_Axis. They then inspect loss curves and set a cutoff. The vendored `cutoff_template.csv` stores 0.01, and `experiment_2.py` drops any saved file whose label-weight field exceeds `--label_weights_cutoff` (default 0.01). That cutoff is a cap on the alignment weight, not a relative band around the best L_DR.

`experiment_1.py` trains one (dataset, method, label weight, missingness, task) and repeats seeds. It passes `label_weights` into CNE or parametric PaCMAP unchanged. `experiment_1_metrics.py` multiplies every non-PaCMAP weight by 10,000 before it looks up the saved file. The paper states the same factor: for methods other than parametric PaCMAP, the implemented label weight is scaled by 10,000 so the alignment term is comparable across objective scales. The script default `--label_weights` is 10, which is 0.001 × 10,000.

Changing λ changes the training objective. In the vendored CNE loss the weight multiplies a PCA cosine term or a concept MSE. Embeddings at different λ share an objective only after that term is removed. Our frozen contrastive reference loss does that: fixed kNN positives, shared negatives, temperature 0.5, and no alignment penalty.

The discussion says a Rashomon approximation needs multiple runs with different seeds, subsamples, or regularization. The paper does not claim those runs are a uniform sample of the continuous set.

## What our earlier pools were

Checkpoints 8–10 fit three seeds at k = 15 and λ = 0, with CNE for 200 epochs and PaCMAP for 450. The widest primary native-loss span was at most 0.022, so the 5% band kept every candidate. A separate λ = 5 run moved trustworthiness by at most 0.006. UMAP at k = 50 was scored as a different objective. Those pools are restarts of one unregularized objective, plus a few small alignment weights in the trainer’s own units. They are not the 47-value scaled sweep, and they are not an enumeration of Definition 3.1.

## Multiplicative band in our code

`membership_mask` keeps Z when

L(Z) ≤ L* + ε × max(|L*|, 1e-8)

for a finite positive ε. ε = 0 keeps ties within 1e-8. ε = ∞ keeps every finite loss. For a nonnegative loss near 0.22, ε = 0.05 is an absolute gap of about 0.011. Definition 3.1’s δ is that absolute gap, chosen from loss curves, not computed as a percentage. This pilot keeps the multiplicative grid so it can be compared with Checkpoints 8–10, and it reports the absolute tolerance next to every row.

## What this pilot can and cannot replicate

The trainers already accept `label_weight`. No vendor file is edited. The noise pilot’s primary pool is 25 restarts at implemented weight 0. That answers whether optimizer restarts of one objective spread out when the neighborhood graph is noisy. It does not fill the paper’s regularization path.

A second generator, run only for replication 0 at σ = 0 and σ = 0.20, uses five implemented weights {0, 10, 100, 1000, 10000}, each with five seeds. That is {0, 0.001, 0.01, 0.1, 1} after the paper’s 10,000 factor, and it matches the 25-restart budget. Every embedding is scored with the unregularized reference loss. The paper’s filename cutoff of 0.01, applied to these implemented weights, would keep only weight 0. That conflict is reported rather than repaired.

Twenty-five seeds are twenty-five optimizer outputs. They are not a uniform sample of the continuous Rashomon set, and a count of those outputs is not the volume of the set.
