# Checkpoint 17B — Swiss roll

Section 3.2 and Figure 4. The data, the 16 input embeddings, Meta-Spec, Multi-SNE, and CoMDS come from the unmodified `scripts/02_swiss_roll_simulation.R`, seed 331, `n = 1000`, `t` uniform on `(pi, 3.4 pi)`. That script's five-worker LoCoMDS grid was killed by the memory cgroup at 5:10 PM Pacific on 10 December 2026. LoCoMDS was resumed with the same `fit_locomds` call and two multisession workers. It finished at 8:47 PM Pacific. The grid itself took 3 hours 35 minutes. No cell hit the iteration limit, and none failed the distinct-points filter.

The latent coordinates used below are the simulation's `(t, height)` before noise and scaling. Replaying `set.seed(331)` reproduces the saved `t` and the saved scaled matrix exactly, so the height column is the one the generator drew.

## Qualitative result

The manuscript's picture is recovered.

PCA, classical MDS, and kernel PCA leave the roll folded: the color runs across a filled rectangle that still stacks the turns. t-SNE and UMAP open the curve and break it into artificial pieces. HLLE and Isomap unroll into filled sheets. LLE unrolls into a curved sheet. Laplacian eigenmaps and PHATE bend the roll into hooks and arches.

CoMDS unrolls the roll into a U. The two color ends sit at the tips. LoCoMDS unrolls it into a filled sheet with one smooth color gradient along the long side. Meta-Spec kernel PCA is an arch. Meta-Spec UMAP breaks into pieces. Multi-SNE does not produce the sheet.

The authors' gallery is `research/checkpoint17b/figures/swiss_authors-1.png`. The hyperparameter comparison is `research/checkpoint17b/figures/swiss_tau_compare.png`.

## Whether the LoCoMDS selection matters

`k_prime` is 41. The best adjusted LCMC below that neighborhood is shared by the percentile-0.2 cells. The value for tau = 0.001 equals the value for tau = 1. The code sorts that tie in an order that lists the smallest tau first, so the reported cell is tau = 0.001, percentile = 0.2, stress 0.278, iteration 107. The tau = 1, percentile = 0.2 cell is the same picture: another filled sheet. The tie break is not what unfolds the roll. Being in that local percentile is.

The REDR default, tau = 0.1 and percentile = 0.5, is not in the tie. Its embedding is a wide U. The global cell, tau = 10 and percentile = 0.5, is a U as well, close to CoMDS. On this dataset the manuscript's local selection is what produces the sheet, and the historical REDR default does not.

The selection uses adjusted LCMC against the original rolled matrix. It does not use the latent coordinates.

## Authors' metrics

These compare each embedding to the scaled 3-dimensional roll, which is the authors' distance. They reward an embedding that keeps the rolled distances. They are not a score of unfolding. Random forests were not run. The full table is `research/checkpoint17b/archive/swiss_roll/authors_eval.csv`.

| Method | Triplet | Spearman | Local LCMC |
| --- | ---: | ---: | ---: |
| Non-metric MDS | 0.850 | 0.854 | 0.514 |
| PCA | 0.837 | 0.829 | 0.463 |
| Multi-SNE | 0.806 | 0.774 | 0.681 |
| Isomap | 0.738 | 0.565 | 0.929 |
| HLLE | 0.732 | 0.603 | 0.651 |
| LoCoMDS | 0.727 | 0.543 | 0.737 |
| t-SNE, perplexity 30 | 0.723 | 0.509 | 0.853 |
| CoMDS | 0.714 | 0.542 | 0.662 |
| UMAP, 30 neighbors | 0.671 | 0.411 | 0.725 |
| Meta-Spec kernel PCA | 0.674 | 0.467 | 0.471 |
| Meta-Spec UMAP | 0.663 | 0.419 | 0.643 |
| LLE | 0.684 | 0.422 | 0.646 |

PCA outscores both consensus methods on triplet accuracy and Spearman correlation because it preserves the rolled geometry. Isomap leads local LCMC. Among the five consensus methods, Multi-SNE leads the two global scores and LoCoMDS leads local LCMC. That ordering is not the Figure 4 claim. The figure's claim is the sheet versus the U, and the figure shows it.

## REDR diagnostic

Scored after the fits were frozen, on one shared draw of 4,000 triplets, seed 331. Intrinsic scores use `(t, height)`. Ambient trustworthiness and continuity use the scaled 3-dimensional roll and `k = 10`. This table did not choose any hyperparameter. The full file is `research/checkpoint17b/archive/swiss_roll/redr_diagnostic.csv`.

| Method | Balanced triplet | Isometric triplet | Arc | Height | Intrinsic neighbors | Procrustes | Ambient trust | Continuity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HLLE | 0.921 | 0.787 | 0.741 | 0.729 | 0.454 | 0.110 | 0.997 | 0.997 |
| LoCoMDS | 0.877 | 0.880 | 0.836 | 0.633 | 0.517 | 0.201 | 0.998 | 0.999 |
| LLE | 0.835 | 0.795 | 0.757 | 0.652 | 0.480 | 0.281 | 0.996 | 0.997 |
| t-SNE, perplexity 30 | 0.823 | 0.947 | 0.909 | 0.565 | 0.626 | 0.310 | 0.999 | 0.999 |
| Isomap | 0.815 | 0.953 | 0.913 | 0.559 | 0.643 | 0.341 | 1.000 | 1.000 |
| UMAP, 30 neighbors | 0.767 | 0.923 | 0.913 | 0.515 | 0.579 | 0.548 | 0.998 | 0.993 |
| CoMDS | 0.749 | 0.882 | 0.882 | 0.521 | 0.516 | 0.566 | 0.979 | 0.995 |
| PCA | 0.715 | 0.628 | 0.584 | 0.741 | 0.347 | 0.626 | 0.880 | 0.994 |
| Multi-SNE | 0.667 | 0.659 | 0.625 | 0.646 | 0.506 | 0.683 | 0.945 | 0.993 |

LoCoMDS is the best consensus method on the balanced intrinsic triplet, the height triplet, and Procrustes distance to the scaled latent rectangle. CoMDS matches it on the arc and on the isometric triplet, which are dominated by the long direction, and falls behind once the two latent axes are balanced. HLLE remains the closest embedding to the rectangle. The diagnostic agrees with the figure: the U keeps arc order and loses the sheet, and the selected LoCoMDS cell recovers more of the sheet than CoMDS or the other consensus methods.
