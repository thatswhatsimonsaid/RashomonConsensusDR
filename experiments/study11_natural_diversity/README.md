# Trained candidate pools

Hypothesis. The within-method contamination and the homogeneously bad method from the planted factorial occur in trained UMAP, InfoNCE, negative t-SNE, NCVis, and PaCMAP.

Data. Swiss roll seed 4000, noise 0.12. S-curve seed 4100, noise 0.08. Stratified digits, 400 points, seed 4200. \(n = 240\) on the manifolds. One replication each.

Candidates. Three training seeds, neighborhood size 15, alignment weight 0. CNE 200 epochs, PaCMAP 450. UMAP at 5 and 50 neighbors, and alignment weight 5, are separate objectives and are not entered into the primary band.

Tolerance. Epsilon grid 0, 0.05, 0.25, 1, infinity. Primary 0.05, inside one method and one \((k, \lambda)\).

Aggregation. Unrestricted CoMDS and LoCoMDS, the 5% band, Gibbs, a trustworthiness trim, size-matched draws, and the maximum-trustworthiness embedding.

Metrics. Balanced intrinsic triplet on the manifolds. Trustworthiness, continuity, and neighborhood preservation on all three. Digits label purity and adjusted Rand are evaluation-only. 2000 triplets.

Command. `PYTHONPATH=redr python redr/scripts/run_natural_diversity.py`

Output. `results/checkpoint8/natural_diversity/`.
