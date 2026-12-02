"""Smallest end-to-end REDR example that does not train a parametric model.

The 5% band in this script is not the native-loss Rashomon rule used in
Checkpoints 2-10. Membership here is 1 minus trustworthiness at 10 neighbors.
That score is comparable across PCA, Isomap, and t-SNE. Native UMAP, PaCMAP,
InfoNCE, negative t-SNE, and NCVis losses are not, and this script does not
compute them. Each embedding is its own objective except the jittered PCA
copy, which shares the PCA objective so the band has something it can drop.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.manifold import Isomap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "redr"))

from redr.comds_bridge import fit_consensus
from redr.manifolds import generate_s_curve
from redr.metrics import neighborhood_preservation
from redr.rashomon import mark_by_loss, method_balanced_weights


def main() -> None:
    out = ROOT / "results" / "quickstart"
    out.mkdir(parents=True, exist_ok=True)
    data = generate_s_curve(n_samples=80, noise=0.08, random_state=0)
    matrix = np.asarray(data["X"], dtype=np.float64)
    arc = np.asarray(data["arc_length"], dtype=float)

    embeddings = {
        "pca": PCA(n_components=2, random_state=0).fit_transform(matrix),
        "isomap_k8": Isomap(n_neighbors=8, n_components=2).fit_transform(matrix),
        "isomap_k20": Isomap(n_neighbors=20, n_components=2).fit_transform(matrix),
        "tsne_perp15": TSNE(
            n_components=2,
            perplexity=15,
            max_iter=500,
            init="pca",
            random_state=0,
        ).fit_transform(matrix),
    }
    rng = np.random.default_rng(1)
    embeddings["pca_jitter"] = embeddings["pca"] + rng.normal(
        scale=1.5, size=embeddings["pca"].shape
    )

    rows = []
    for name, embedding in embeddings.items():
        trust = float(trustworthiness(matrix, embedding, n_neighbors=10))
        rows.append(
            {
                "embedding_id": name,
                "method": "pca" if name.startswith("pca") else name,
                "structural_loss": 1.0 - trust,
                "trustworthiness": trust,
                "neighborhood_preservation": neighborhood_preservation(matrix, embedding, 10),
            }
        )
    frame = pd.DataFrame(rows)
    marked = mark_by_loss(frame, "structural_loss", epsilon=0.05, group_cols=("method",))
    marked.to_csv(out / "candidates.csv", index=False)
    kept = marked.loc[marked["in_rashomon"]].copy()
    views = [np.asarray(embeddings[name], dtype=np.float64) for name in kept["embedding_id"]]
    weights = method_balanced_weights(kept)
    result = fit_consensus(
        views,
        out / "consensus",
        kind="comds",
        weights=weights,
        observation_ids=data["observation_ids"],
    )
    consensus = np.asarray(result["embedding"], dtype=np.float64)
    np.save(out / "consensus.npy", consensus)
    pd.DataFrame(consensus, columns=["dim1", "dim2"]).to_csv(out / "consensus.csv", index=False)

    panels = [(name, embeddings[name]) for name in ("pca", "isomap_k8", "tsne_perp15")]
    panels.append(("comds", consensus))
    figure, axes = plt.subplots(1, 4, figsize=(10.4, 2.8))
    for axis, (name, embedding) in zip(axes, panels):
        axis.scatter(embedding[:, 0], embedding[:, 1], c=arc, s=12, cmap="viridis")
        axis.set_title(name)
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle("S-curve, n=80, colored by arc length. One draw, not a study result.")
    figure.tight_layout()
    figure.savefig(out / "comparison.png", dpi=140)
    plt.close(figure)

    dropped = marked.loc[~marked["in_rashomon"], "embedding_id"].tolist()
    print("membership: 1 - trustworthiness(k=10), not a native training loss")
    print(f"kept {len(kept)} of {len(marked)}: {kept['embedding_id'].tolist()}")
    print(f"dropped: {dropped}")
    print(f"stress {result['stress']:.4f}")
    print(f"wrote {out / 'comparison.png'}")


if __name__ == "__main__":
    main()
