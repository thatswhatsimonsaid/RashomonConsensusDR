"""Compare two 2-d embeddings after centering and orthogonal Procrustes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr


def load(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",")


def align(reference: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, float]:
    ref = reference - reference.mean(axis=0)
    alt = other - other.mean(axis=0)
    rotation, _ = orthogonal_procrustes(alt, ref)
    aligned = alt @ rotation
    rmse = float(np.sqrt(np.mean((aligned - ref) ** 2)))
    return aligned, rmse


def knn_overlap(a: np.ndarray, b: np.ndarray, k: int = 15) -> float:
    def neighbors(x: np.ndarray) -> np.ndarray:
        distance = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2)
        np.fill_diagonal(distance, np.inf)
        return np.argsort(distance, axis=1, kind="mergesort")[:, :k]

    left, right = neighbors(a), neighbors(b)
    return float(np.mean([
        len(set(left[i]).intersection(right[i])) / k for i in range(len(a))
    ]))


def distance_spearman(a: np.ndarray, b: np.ndarray, seed: int = 331) -> float:
    rng = np.random.default_rng(seed)
    n = len(a)
    take = min(n, 400)
    index = np.sort(rng.choice(n, size=take, replace=False))
    def condensed(x: np.ndarray) -> np.ndarray:
        diff = x[:, None, :] - x[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        return dist[np.triu_indices(len(x), k=1)]
    rho, _ = spearmanr(condensed(a[index]), condensed(b[index]))
    return float(rho)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference")
    parser.add_argument("other")
    parser.add_argument("--label", default="comparison")
    args = parser.parse_args()
    ref = load(Path(args.reference))
    other = load(Path(args.other))
    _, rmse = align(ref, other)
    print(
        f"{args.label}  rmse={rmse:.6g}  "
        f"knn15={knn_overlap(ref, other):.4f}  "
        f"dist_spearman={distance_spearman(ref, other):.4f}"
    )


if __name__ == "__main__":
    main()
