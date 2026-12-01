# Research overview

REDR tests one idea. Draw several dimension-reduction embeddings that are near-optimal for their own objectives, and ask whether consensus multidimensional scaling of those embeddings is better than keeping the best one. The record runs from a working prototype to a diagnostic that says, on the pools we trained, the answer is no.

The checkpoints are exploratory except where a section says a seed block was frozen in advance. Latent coordinates and labels score embeddings. They do not choose them, except on rows marked oracle.

## Question A: Does native-loss Rashomon restriction improve consensus?

Checkpoints 1–3.

The first implementation had to show that a Python pool can be filtered by a method-specific loss and sent to unmodified CoMDS and LoCoMDS. Checkpoint 1 did that on Iris (\(n = 150\)), a Swiss roll (\(n = 300\)), and a 200-point MNIST subset. The 5% band rejected under-trained runs. On Iris every full embedding had trustworthiness between 0.972 and 0.979, so local metrics could not separate the consensuses. On the Swiss roll the PaCMAP probe kept an embedding with worse trustworthiness than one it rejected. The report is [`redr/REPORT.md`](../redr/REPORT.md). These are finite candidate lists, not a continuous Rashomon set.

Checkpoint 2 separated the training loss from a reference loss with frozen neighbors, and compared epsilon on Iris and an S-curve. Native loss and trustworthiness are not the same ranking. Figures are under [`redr/results/checkpoint2/`](../redr/results/checkpoint2).

Checkpoint 3 repeated an S-curve protocol at seeds 1000–1004 with UMAP, InfoNCE, and PaCMAP, and scored both the raw unfolding and a version in which each intrinsic axis has unit variance. The isometric score, dominated by arc length, had favored a tight band. The balanced score does not. A controlled ensemble of 25 replications, with an oracle row labeled as such, is in [`results/checkpoint3/controlled_ensembles/`](../results/checkpoint3/controlled_ensembles). The lesson was that the evaluation target had to show the short axis, and that a loss gate is not automatically a geometry gate.

## Question B: Can consensus combine complementary geometric information?

Checkpoints 4–5.

Checkpoint 4 built the situation in which aggregation should help: planted views of a square, each missing a different direction, plus nuisance coordinates. Uniform CoMDS of every view beat the single view chosen by structural loss by 0.12 to 0.17 balanced triplet accuracy on the square, the long rectangle, and the stretched rectangle, and by 0.019 on the hidden square. Trustworthiness moved the other way. The best single view was the most faithful to ambient neighborhoods and the worst at the missing direction. Four replications, seeds in [`experiments/study8_complementary/config.yaml`](../experiments/study8_complementary/config.yaml). This is a planted result. It is not a UMAP result.

Checkpoint 5 asked whether a rule that does not know the blocks can find those complementary views. Known-block concatenation beat block-wise CoMDS. Automatic Rashomon rules did not beat Isomap or that concatenation. A diversity-first rule hurt. Mutual-information concatenation helped only before a rotation. The self-view band removed the second curve. Three replications. Tables are under [`results/checkpoint5/`](../results/checkpoint5).

The complementary gain is real when the views are built to be complementary. It did not survive an attempt to discover those views from observations alone.

## Question C: Does the original idea succeed on representative DR benchmarks?

Checkpoint 6.

One Gaussian mixture and one Swiss roll, following An and Tang’s simulations, with eleven classical views and thirty parametric embeddings from the RashomonDR families. On the mixture the clusters are already separated and consensus reaches adjusted Rand 1. On the Swiss roll the best InfoNCE embedding scored 0.792 balanced triplet accuracy and unrestricted CoMDS of the thirty parametric embeddings scored 0.750. The 5% loss band scored 0.753. An overlap band, quality weights, and size-matched draws stayed within 0.003 of the unrestricted fit. Common-knowledge UMAP scored 0.706. One replication, seed 331. The report is [`research/CHECKPOINT_6_REPORT.md`](CHECKPOINT_6_REPORT.md).

The original proposal, a method-specific Rashomon set aggregated by CoMDS, did not improve on unrestricted aggregation or on the best single embedding in the simulations that motivated the two source papers.

## Question D: Under what conditions does Rashomon filtering help or hurt?

Checkpoints 7–8.

Checkpoint 7 separated quality from diversity on planted squares, \(n = 80\), three methods, four draws, four replications, seeds 11000–11003. The selection score was informative, weak, null, or misleading. The primary metric was the balanced triplet.

The band beat unrestricted CoMDS when bad draws sat inside every method and the score tracked error: severe identical copies, about +0.042, 4 of 4. Full-pool Gibbs matched or beat the band there, about −0.009 for the band against Gibbs. The same band lost about 0.40 when one method was a systematic mis-pairing, because a relative tolerance keeps that method and uniform weights then follow it. Method-balanced weights on the same retained set scored 0.924 against 0.530 for uniform weights. An oracle score inside each method still lost to the pool that ignored the bad score. Epsilon 0.05 was the worst point on that harmful curve. A frozen repeat at seeds 21000–21003 kept the signs. The harmful magnitude was less stable because one replication kept a faithful majority.

A Swiss roll with a planted permuted t-SNE family, seeds 3000–3003, kept all four permuted embeddings under the 5% band. Balanced triplet 0.599 against 0.638 for unrestricted CoMDS and 0.675 for a trim that dropped the permuted family.

Checkpoint 8 asked whether either regime occurs in trained UMAP, InfoNCE, negative t-SNE, NCVis, and PaCMAP. Two hundred CNE epochs and 450 PaCMAP epochs. Three seeds, \(k = 15\), alignment weight 0. Swiss roll, S-curve, and a 400-point digits subset, one seed each. The widest primary native span was 0.022. The 5% band kept all 15 embeddings, so Rashomon CoMDS was unrestricted CoMDS. No primary method was 0.08 worse in trustworthiness than the others. UMAP at 50 neighbors was weaker and internally consistent, and it is a different objective, so its losses were not pooled with \(k = 15\). The latent triplets showed a shared missing short axis, not a split of the two axes across methods. The best single embedding beat the consensus.

Trained pools did not contain the contaminated-within-method regime or a homogeneously bad method inside one fixed objective. The mechanism Checkpoint 7 isolated was not what these algorithms produced.

## Question E: Can cross-objective diversity improve consensus?

Checkpoint 9.

Twenty configurations: UMAP at 5, 15, 30, and 50 neighbors; InfoNCE and NCVis at 15 and 50; negative t-SNE at two spectra; PaCMAP at 10 and 30 neighbors; t-SNE at perplexities 10, 30, and 50; Isomap at 8, 15, and 30; PCA. Three seeds. S-curve and Swiss roll, three data seeds each, \(n = 240\); digits, 300 points, three seeds; one S-curve with ten nuisance dimensions and one seed. Native losses stayed inside one configuration.

Seeds of one configuration had 15-neighborhood overlap near 0.82. Different configurations overlapped near 0.52 to 0.57. On the S-curve every nonlinear configuration had mean height-triplet accuracy between 0.53 and 0.61. UMAP at 50 neighbors raised height from 0.535 to 0.607 and dropped arc from 0.874 to 0.619. Full-pool CoMDS scored 0.728 against 0.763 for the fixed-objective pool and 0.778 for the best default UMAP. The 5% band was inactive on digits. Where it removed anyone it removed one or two seeds, and the consensus did not improve. The nuisance dimensions collapsed the arc for every method.

Heterogeneous objectives are a real ensemble. They are not complementary specialists, and the Rashomon restriction on them is almost inactive. Calling the ensemble a Rashomon method would mis-name a result that the restriction did not produce.

## Question F: Can observable disagreement predict when consensus is worthwhile?

Checkpoint 10.

No new embeddings. The stored Checkpoint 4–9 tables were scored as consensus minus the embedding an unsupervised rule would have returned. On trained pools that difference was negative in 9 of 10 balanced-triplet comparisons, from −0.083 to −0.008. The nuisance S-curve was +0.009 and lost 0.122 trustworthiness. Quality weights beat the trust-selected embedding in 0 of 8 stored comparisons, and LoCoMDS in 0 of 10. The nuisance comparisons for those two rules are zero.

In the planted factorial the same pairwise disagreement occurs with a gain and with a loss. High-quality cells gain a few hundredths. Severe cells lose. Checkpoint 4’s complementary views, the ones with a gain of 0.12 to 0.17, have between-view overlap of 0.06 to 0.18, below the trained pools. The nuisance pool sits in between, at overlap 0.21, and does not gain. That gap describes these studies. It was not turned into a threshold. No selector was fit.

## Where the project stands

The software path from a candidate pool to a CoMDS embedding works. A within-method loss band helps in a planted cell where every method contains bad draws and the score tracks error, and Gibbs weights do the same job. The band hurts when an entire method is wrong in the same way. Trained algorithms at a fixed objective do not present either cell. Changing the objective creates disagreement without splitting the intrinsic axes, and the consensus of that disagreement loses to the best member.

Open questions, none of which are answered by another epsilon on these pools:

- Is there a trained objective that preserves a direction the others lose, rather than trading the long axis for a small gain on the short one?
- Is there an unsupervised score that ranks that objective above the locally faithful embeddings? Trustworthiness does the opposite on the S-curve and the Swiss roll.
- If both exist, does CoMDS of those views beat the single best view on a metric that was not used to choose them?

Until those two inputs exist, there is nothing further for a consensus to combine.
