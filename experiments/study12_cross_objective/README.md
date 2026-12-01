# Cross-objective pools

Hypothesis. Near-optimal embeddings from different objectives carry complementary geometry, and a within-configuration Rashomon band improves their consensus.

Data. S-curve seeds 5100–5102, noise 0.08. Swiss roll seeds 5200–5202, noise 0.12. Stratified digits, 300 points, seeds 5300–5302. One S-curve with 10 nuisance dimensions, seed 5400, one training seed. Manifold \(n = 240\).

Candidates. UMAP at 5, 15, 30, 50 neighbors. InfoNCE at 15 and 50. Negative t-SNE at spectrum 0 with 15 and 50 neighbors and spectrum 1 with 15. NCVis at 15 and 50. PaCMAP at 10 and 30 neighbors. t-SNE at perplexity 10, 30, 50. Isomap at 8, 15, 30. PCA. Three training seeds where the method is random. CNE 200 epochs, PaCMAP 450, t-SNE 1000 iterations. Alignment weight 0. Negative samples 5.

Tolerance. \(\epsilon = 0.05\), scale \(\max(|L^\star|, 10^{-8})\), inside one `config_id` only.

Aggregation. The best trustworthiness embedding, fixed-objective CoMDS and LoCoMDS, one default per algorithm, the full pool under uniform, method-balanced, configuration-balanced, Gibbs, and quality weights, a trustworthiness trim, and the hierarchical band when it drops someone.

Metrics. Balanced triplet is primary on the manifolds. Isometric, arc, and height triplets are reported. Trustworthiness and neighborhood preservation at 5, 15, and 30. Digits label purity and adjusted Rand are evaluation-only. 2000 triplets.

Command. `PYTHONPATH=redr python redr/scripts/run_cross_objective.py`

Output. `results/checkpoint9/cross_objective/`.
