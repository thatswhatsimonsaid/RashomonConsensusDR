"""Compare saved Sun graphs. No new refits."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from common import CP17E, WORK, context_for, log, pools
from redr.metrics import knn_indices


def as_directed(edges: np.ndarray) -> np.ndarray:
    edges = np.asarray(edges)
    if edges.ndim == 2 and edges.shape[1] == 2:
        return edges.astype(int)
    if edges.ndim == 2:
        rows = np.repeat(np.arange(edges.shape[0]), edges.shape[1])
        cols = edges.reshape(-1)
        return np.column_stack([rows, cols]).astype(int)
    raise ValueError(f"unexpected edge array shape {edges.shape}")


def edge_key(edges: np.ndarray) -> set[tuple[int, int]]:
    return {(int(source), int(target)) for source, target in edges}


def latent_sets(reference: np.ndarray) -> list[set[int]]:
    array = np.asarray(reference, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    neighbors = knn_indices(array, 10)
    return [set(row.tolist()) for row in neighbors]


def describe(edges: np.ndarray, ambient: set[tuple[int, int]], truths: dict[str, list[set[int]]], arc: np.ndarray, height: np.ndarray) -> dict:
    directed = edge_key(edges)
    n = len(arc)
    overlap = directed & ambient
    added = directed - ambient
    removed = ambient - directed
    precision = {}
    recall = {}
    for name, sets in truths.items():
        if not directed:
            precision[name] = float("nan")
            recall[name] = float("nan")
            continue
        true_hits = sum(target in sets[source] for source, target in directed)
        precision[name] = true_hits / len(directed)
        truth_count = sum(len(item) for item in sets)
        recovered = sum(target in sets[source] and (source, target) in directed for source in range(n) for target in sets[source])
        recall[name] = recovered / truth_count if truth_count else float("nan")
    sources = edges[:, 0]
    targets = edges[:, 1]
    undirected = {tuple(sorted((int(a), int(b)))) for a, b in edges}
    matrix = csr_matrix((np.ones(len(undirected)), ([a for a, _b in undirected], [b for _a, b in undirected])), shape=(n, n))
    matrix = matrix + matrix.T
    components, labels = connected_components(matrix, directed=False)
    degrees = np.bincount(sources, minlength=n)
    return {
        "n_edges": len(directed),
        "edge_overlap_with_ambient": len(overlap) / len(ambient) if ambient else float("nan"),
        "edges_added": len(added),
        "edges_removed": len(removed),
        "latent_precision_balanced": precision["balanced"],
        "latent_recall_balanced": recall["balanced"],
        "latent_precision_arc": precision["arc_length"],
        "latent_recall_arc": recall["arc_length"],
        "latent_precision_height": precision["height"],
        "latent_recall_height": recall["height"],
        "arc_gap_median": float(np.median(np.abs(arc[sources] - arc[targets]))),
        "arc_gap_mean": float(np.mean(np.abs(arc[sources] - arc[targets]))),
        "height_gap_median": float(np.median(np.abs(height[sources] - height[targets]))),
        "height_gap_mean": float(np.mean(np.abs(height[sources] - height[targets]))),
        "n_components": int(components),
        "largest_component": int(np.bincount(labels).max()),
        "degree_mean": float(degrees.mean()),
        "degree_min": int(degrees.min()),
        "degree_max": int(degrees.max()),
    }


def graph_dirs(pool: dict) -> list[tuple[str, Path]]:
    found = []
    for root in pool["saved_roots"]:
        method = Path(root) / "sun_refit"
        if not method.is_dir():
            continue
        for condition in sorted(method.iterdir()):
            edges = condition / "edges.npy"
            if edges.exists():
                found.append((condition.name, edges))
    return found


def main() -> None:
    rows = []
    embedding = pd.read_csv(CP17E / "evaluation.csv")
    for pool in pools():
        context = context_for(pool)
        latent = context["latent"]
        arc = np.asarray(context["arc"], dtype=np.float64)
        height = latent[:, 1]
        balanced = latent / latent.std(axis=0, ddof=0)
        truths = {
            "balanced": latent_sets(balanced),
            "arc_length": latent_sets(arc),
            "height": latent_sets(height),
        }
        ambient_edges = as_directed(np.load(pool["pair_neighbors"]))
        ambient = edge_key(ambient_edges)
        base = describe(ambient_edges, ambient, truths, arc, height)
        base.update({
            "pool": pool["pool"],
            "graph": "ambient_10nn",
            "family": "ambient",
            "embedding_balanced_triplet": None,
        })
        rows.append(base)
        for name, path in graph_dirs(pool):
            edges = as_directed(np.load(path))
            stats = describe(edges, ambient, truths, arc, height)
            family = "random" if name.startswith("random_") else name
            block = "epsilon" if pool["pool"] == "archived_swiss" else "realization"
            condition = name
            score = embedding[
                (embedding.block == block)
                & (embedding.dataset == pool["dataset"])
                & (embedding.data_seed == pool["data_seed"])
                & (embedding.method == "sun_refit")
                & (embedding.condition == condition)
            ]
            stats.update({
                "pool": pool["pool"],
                "graph": name,
                "family": family,
                "embedding_balanced_triplet": None if score.empty else float(score.iloc[0].intrinsic_triplet_balanced),
            })
            rows.append(stats)
        log(f"sun graphs {pool['pool']} {len(graph_dirs(pool))} refined graphs")
    table = pd.DataFrame(rows)
    table.to_csv(WORK / "sun_graphs.csv", index=False)
    log(f"sun graph rows {len(table)}")


if __name__ == "__main__":
    from pathlib import Path
    main()
