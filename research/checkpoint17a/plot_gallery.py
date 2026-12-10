"""Gallery of embeddings written by the unmodified RashomonDR scripts."""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np


def _load_grid(results: str, dataset: str, method: str, task: str):
    directory = os.path.join(results, "embeddings", dataset, method, task)
    items = []
    if not os.path.isdir(directory):
        return items
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".npy"):
            continue
        weight_s, _missing, seed_s = name[: -len(".npy")].split("_")
        items.append((float(weight_s), int(seed_s), np.load(os.path.join(directory, name))))
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--dataset", default="USPS")
    parser.add_argument("--method", default="pacmap")
    parser.add_argument("--task", default="pca")
    parser.add_argument("--out", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--weights", default="", help="Comma-separated label weights to keep. Empty keeps all.")
    args = parser.parse_args()
    keep = None if args.weights == "" else {float(part) for part in args.weights.split(",")}

    labels = np.load(args.labels)
    items = _load_grid(args.results, args.dataset, args.method, args.task)
    if keep is not None:
        items = [item for item in items if item[0] in keep]
    refined = []
    refined_dir = os.path.join(args.results, "common_knowledge_embeddings")
    if os.path.isdir(refined_dir):
        prefix = f"{args.dataset}_{args.method}_{args.task}_"
        for name in sorted(os.listdir(refined_dir)):
            if name.startswith(prefix) and name.endswith(".npy"):
                seed = int(name[: -len(".npy")].split("_")[-1])
                refined.append((seed, np.load(os.path.join(refined_dir, name))))

    by_seed = {}
    for weight, seed, embedding in items:
        by_seed.setdefault(seed, []).append((weight, embedding))
    for seed, embedding in refined:
        by_seed.setdefault(seed, []).append((None, embedding))
    if not by_seed:
        raise SystemExit("no embeddings")
    seeds = sorted(by_seed)
    width = max(len(by_seed[seed]) for seed in seeds)
    fig, axes = plt.subplots(len(seeds), width, figsize=(2.6 * width, 2.7 * len(seeds)), squeeze=False)
    for row, seed in enumerate(seeds):
        panels = by_seed[seed]
        for col in range(width):
            axis = axes[row, col]
            if col >= len(panels):
                axis.axis("off")
                continue
            weight, embedding = panels[col]
            axis.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap="Spectral", s=3, linewidths=0)
            axis.set_title("refined" if weight is None else f"λ={weight:g}")
            axis.set_xticks([])
            axis.set_yticks([])
            if col == 0:
                axis.set_ylabel(f"seed {seed}")
    fig.suptitle(args.title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=140)
    print(args.out, "rows", len(seeds), "cols", width)


if __name__ == "__main__":
    main()
