"""Draw the manuscript embeddings. Colors are labels or the latent coordinate."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MAIN = [
    ("PCA", "inputs/PCA.csv"),
    ("MDS", "inputs/MDS.csv"),
    ("kPCA sigma 0.01", "inputs/kPCA_sigma_0_01_.csv"),
    ("t-SNE perplexity 30", "inputs/tSNE_perplexity_30_.csv"),
    ("UMAP neighbors 30", "inputs/UMAP_neighbors_30_.csv"),
    ("HLLE", "inputs/HLLE.csv"),
    ("PHATE neighbors 30", "inputs/PHATE_neighbors_30_.csv"),
    ("LEIM", "inputs/LEIM.csv"),
    ("CoMDS", "comds.csv"),
    ("LoCoMDS", "locomds.csv"),
    ("Meta-Spec kPCA", "metaspec_kpca.csv"),
    ("Meta-Spec UMAP", "metaspec_umap.csv"),
    ("Multi-SNE", "multisne.csv"),
]


def load_color(directory: Path) -> np.ndarray:
    labels = directory / "labels.txt"
    if labels.exists():
        return np.array(labels.read_text().splitlines())
    values = np.loadtxt(directory / "labels.csv")
    return np.asarray(values, dtype=float)


def panel(ax, path: Path, color, title: str) -> None:
    xy = np.loadtxt(path, delimiter=",")
    if color.dtype.kind in "UOS":
        for level in dict.fromkeys(color.tolist()):
            mask = color == level
            ax.scatter(xy[mask, 0], xy[mask, 1], s=4, linewidths=0, label=str(level))
    else:
        ax.scatter(xy[:, 0], xy[:, 1], c=color, s=4, cmap="viridis", linewidths=0)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="datalim")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--all-inputs", action="store_true")
    args = parser.parse_args()
    directory = Path(args.dir)
    color = load_color(directory)
    if args.all_inputs:
        items = [(path.stem.replace("_", " "), path) for path in sorted((directory / "inputs").glob("*.csv"))]
        items += [
            ("CoMDS", directory / "comds.csv"),
            ("LoCoMDS", directory / "locomds.csv"),
            ("Meta-Spec kPCA", directory / "metaspec_kpca.csv"),
            ("Meta-Spec UMAP", directory / "metaspec_umap.csv"),
            ("Multi-SNE", directory / "multisne.csv"),
        ]
    else:
        items = [(title, directory / rel) for title, rel in MAIN]
    ncol = 4
    nrow = int(np.ceil(len(items) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 2.4 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, (title, path) in zip(axes, items):
        panel(ax, path, color, title)
    for ax in axes[len(items):]:
        ax.axis("off")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140)
    print(args.out)


if __name__ == "__main__":
    main()
