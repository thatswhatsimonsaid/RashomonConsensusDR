# Synthetic experiments

Two kinds of candidate appear in this project. A trained or classical embedding is the output of PCA, Isomap, t-SNE, UMAP, InfoNCE, negative t-SNE, NCVis, or PaCMAP on a point cloud. A planted embedding is a geometric perturbation of a known shape. It was never produced by those algorithms. Reports label the second kind as planted, synthetic copies, or controlled. A result about UMAP is not a result about a warped square, and the reverse is also true.

Latent coordinates are used to build some of these clouds and to score embeddings afterwards. They are not passed to a trainer.

## Gaussian mixture

`mixture_of_gaussians` in `redr/redr/paper_views.py`. Three Gaussian clusters in \(\mathbb{R}^3\), sizes 150, 200, and 250, means \((-3,-2,0)\), \((2,-4,1)\), and \((0,6,6)\), with a shared base covariance plus a random shock. The seed is 331. Observations are standardized. This is the cluster simulation used by An and Tang, reimplemented here rather than loaded from their saved files.

It asks whether consensus is needed once clusters are already separated. In Checkpoint 6, PCA and the consensus both reach adjusted Rand 1. The mixture does not stress local manifold recovery.

A second draw adds isotropic Gaussian noise of scale 0.25 and standardizes again (`results/checkpoint6/noise.csv`). The comparison is the Procrustes distance between embeddings of the clean and noisy clouds.

## Swiss roll

Two generators.

The manifold generator in `redr/redr/manifolds.py` matches scikit-learn’s `make_swiss_roll`, including the `RandomState` order. The angle \(t\) runs from \(1.5\pi\) to \(4.5\pi\). The height is uniform on \([0, 21]\). The intrinsic arc is the integral of \(\sqrt{1+t^2}\),

\[
\frac{1}{2}\big(t\sqrt{1+t^2} + \mathrm{arcsinh}\, t\big),
\]

not \(t\) itself. Noise is added in the ambient coordinates. Checkpoints 3, 7, 8, and 9 use this generator. Sample sizes are 180–400 and the noise level is in the study config, typically 0.05 or 0.12.

The paper generator in `redr/redr/paper_views.py` uses \(t \in [\pi, 3.5\pi]\), width uniform on \([-1, 1]\), and noise 0.1 at seed 331. Checkpoint 6 uses this one so the comparison is with the An and Tang simulation. Its intrinsic coordinates are \((t, \mathrm{width})\), not arc length. Do not pool scores from the two generators.

The scientific question is whether an embedding unfolds both intrinsic directions. Neighborhood methods often preserve local neighborhoods on the roll without laying both axes out. The balanced triplet asks about both axes. The isometric triplet is dominated by the long direction.

## S-curve

`generate_s_curve` matches scikit-learn’s `make_s_curve`. The parameter \(t\) is uniform on \((-1.5\pi, 1.5\pi)\). The curve in the \(xz\)-plane has unit speed, so arc length is \(t\). Height is uniform on \([0, 2]\). Ambient noise is added after the clean curve is built. Checkpoints 2, 3, 8, and 9 use this cloud. The short axis is the height. A high arc triplet and a height triplet near one half means the method ordered the curve and lost the height.

## Noisy manifolds

Noise in the generators is isotropic Gaussian noise in the ambient coordinates of the clean surface, with the scale stored as `noise` in the config. It is not a change of the intrinsic coordinates. Checkpoint 6’s extra noise column is a second, larger perturbation of an already standardized mixture, scale 0.25, seed 7.

## Nuisance dimensions

Checkpoint 9, seed 5400, appends 10 independent standard normal columns to a standardized S-curve and standardizes again. The intrinsic coordinates are unchanged. One training seed is used. The question is whether any objective ignores the extra columns and keeps the arc that the others lose. In that run every method lost the arc. The Rashomon band cannot operate, because each configuration has a single embedding.

Checkpoint 4’s complementary squares also append 8 nuisance coordinates. Those views are planted from the latent square. They are not trained embeddings of a nuisance-corrupted point cloud.

## Complementary embeddings

Checkpoint 4 builds a latent square or rectangle and gives each method a different damaged view of it. One view can see the first axis and not the second. The structural loss used for selection is multiscale neighborhood preservation on the full observation matrix, which includes the nuisance columns. The latent square is the evaluation target.

This is a planted mechanism. It tests whether CoMDS can combine two incomplete views when each view really does hold a direction the other lacks. It does not test whether UMAP and t-SNE produce such views on their own. Between-view neighborhood overlap in those conditions is about 0.06 to 0.18. Trained pools in later checkpoints overlap much more.

## Shared systematic distortions

In the Checkpoint 7 factorial, quality level `shared` applies the same axis shrink to every candidate. Filtering cannot remove an error that every member carries. The embeddings are perturbations of a square of \(n = 80\) points, three methods and four draws, not outputs of UMAP or t-SNE.

## Randomly contaminated embeddings

Quality levels `high`, `mostly_high`, `mixed`, and `severe` change how many draws inside a method are distorted and how hard. Diversity level `identical` makes the methods noisy copies of one geometry. `moderate` is a smooth warp. The selection score is a noisy, weak, null, or misleading copy of the latent error, or the latent error itself on rows labeled oracle. Seeds for the main factorial are 11000–11003. A frozen confirmation uses 21000–21003.

The question is when a within-method 5% band changes CoMDS, relative to Gibbs weights, a global trim, and the best single draw.

## Homogeneously distorted families

Diversity level `harmful` makes one entire method a systematic mis-pairing, such as a row permutation, while its own members still agree with each other. A relative band inside that method keeps the method, because its best member is still bad. Uniform weights then give that method equal mass with the faithful ones.

Checkpoint 7 also plants this failure on a real Swiss roll: Isomap, t-SNE, UMAP, and jittered PCA, plus a row-rolled copy of each t-SNE stored as its own family. Seeds 3000–3003, \(n = 180\). The 5% band kept all four permuted embeddings. That run mixes trained classical methods with one planted bad family. The report says which family was planted.

## How to read a figure

A scatter of an S-curve colored by arc length is a picture of one embedding, not a metric. A bar chart of balanced triplet accuracy is the comparison. Error bars in the factorial summaries are the standard deviation across the stated replications, not a confidence interval for a larger population. Captions in [`research/CONSOLIDATED_FINDINGS.md`](../research/CONSOLIDATED_FINDINGS.md) name the data, the metric, and the replication count.
