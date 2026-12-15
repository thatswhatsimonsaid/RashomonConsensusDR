"""Which frozen triplets and latent neighbors each candidate and aggregate recover."""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import (
    PRIMARY,
    CP17E,
    finished_embedding,
    load_embedding,
    log,
    pools,
    read_names,
    score_file,
    WORK,
    context_for,
)

METHODS = [
    "comds",
    "procrustes_gpa",
    "procrustes_oneshot",
    "averaged_distance_mds",
    "concat_pca",
    "mean_affinity_spectral",
    "metaspec_kpca",
    "metaspec_umap",
    "sun_refit",
    "multisne",
    "locomds_fixed",
    "locomds_tuned",
]


def hits(reference: np.ndarray, embedding: np.ndarray, triplets: np.ndarray, usable: np.ndarray) -> np.ndarray:
    i, j, k = triplets[:, 0], triplets[:, 1], triplets[:, 2]
    reference = np.asarray(reference, dtype=np.float64)
    if reference.ndim == 1:
        reference = reference[:, None]
    left = np.linalg.norm(reference[i] - reference[j], axis=1)
    right = np.linalg.norm(reference[i] - reference[k], axis=1)
    embedding = np.asarray(embedding, dtype=np.float64)
    embedded_left = np.linalg.norm(embedding[i] - embedding[j], axis=1)
    embedded_right = np.linalg.norm(embedding[i] - embedding[k], axis=1)
    agree = (left < right) == (embedded_left < embedded_right)
    out = np.full(len(triplets), False)
    out[usable] = agree[usable]
    return out


def usable_mask(reference: np.ndarray, triplets: np.ndarray) -> np.ndarray:
    i, j, k = triplets[:, 0], triplets[:, 1], triplets[:, 2]
    reference = np.asarray(reference, dtype=np.float64)
    if reference.ndim == 1:
        reference = reference[:, None]
    left = np.linalg.norm(reference[i] - reference[j], axis=1)
    right = np.linalg.norm(reference[i] - reference[k], axis=1)
    return np.abs(left - right) > 1e-8


def load_condition(pool: dict, method: str, condition: str) -> list[np.ndarray]:
    folder = {
        "averaged_distance_mds": ["averaged_distance_mds", "distance_mds"],
        "mean_affinity_spectral": ["mean_affinity_spectral", "spectral"],
        "metaspec_kpca": ["metaspec"],
        "metaspec_umap": ["metaspec"],
    }.get(method, [method])
    for root in pool["saved_roots"]:
        for name in folder:
            path = root / name / condition
            if method == "sun_refit":
                seeds = [path / f"seed_{seed}.npy" for seed in (0, 1, 2)]
                if all(item.exists() for item in seeds):
                    return [np.load(item) for item in seeds]
                continue
            if method == "metaspec_kpca" and (path / "kpca.csv").exists():
                return [np.loadtxt(path / "kpca.csv", delimiter=",")]
            if method == "metaspec_umap" and (path / "umap.csv").exists():
                return [np.loadtxt(path / "umap.csv", delimiter=",")]
            if (path / "embedding.npy").exists():
                return [np.load(path / "embedding.npy")]
            if (path / "embedding.csv").exists():
                return [np.loadtxt(path / "embedding.csv", delimiter=",")]
    return []


def summarize(name: str, recovered: np.ndarray, usable: np.ndarray) -> dict:
    used = recovered[:, usable]
    count = used.shape[1]
    per_candidate = used.mean(axis=1) if used.size else np.array([])
    all_correct = used.all(axis=0) if used.size else np.array([])
    none_correct = ~used.any(axis=0) if used.size else np.array([])
    return {
        "endpoint": name,
        "n_usable_triplets": int(count),
        "mean_candidate_accuracy": float(per_candidate.mean()) if per_candidate.size else float("nan"),
        "best_candidate_accuracy": float(per_candidate.max()) if per_candidate.size else float("nan"),
        "worst_candidate_accuracy": float(per_candidate.min()) if per_candidate.size else float("nan"),
        "fraction_recovered_by_every_candidate": float(all_correct.mean()) if count else float("nan"),
        "fraction_recovered_by_no_candidate": float(none_correct.mean()) if count else float("nan"),
        "fraction_recovered_by_some_candidates": float((~all_correct & ~none_correct).mean()) if count else float("nan"),
        "median_candidate_coverage": float(np.median(used.mean(axis=0))) if count else float("nan"),
    }


def neighbor_summary(reference: np.ndarray, views: list[np.ndarray]) -> dict:
    from redr.metrics import knn_indices

    reference = np.asarray(reference, dtype=np.float64)
    if reference.ndim == 1:
        reference = reference[:, None]
    truth = knn_indices(reference, 10)
    n = len(reference)
    truth_sets = [set(row.tolist()) for row in truth]
    preserved = np.zeros((len(views), n, 10), dtype=bool)
    for index, view in enumerate(views):
        predicted = knn_indices(view, 10)
        for point in range(n):
            found = set(predicted[point].tolist())
            for slot, neighbor in enumerate(truth[point]):
                preserved[index, point, slot] = neighbor in found
    flat = preserved.reshape(len(views), -1)
    return {
        "fraction_latent_neighbors_in_every_candidate": float(flat.all(axis=0).mean()),
        "fraction_latent_neighbors_in_no_candidate": float((~flat.any(axis=0)).mean()),
        "fraction_latent_neighbors_in_some_candidates": float((flat.any(axis=0) & ~flat.all(axis=0)).mean()),
        "mean_candidate_neighbor_recall": float(flat.mean()),
    }


def main() -> None:
    rows = []
    relation_rows = []
    for pool in pools():
        context = context_for(pool)
        latent = context["latent"]
        arc = context["arc"]
        height = latent[:, 1]
        balanced = latent.copy()
        balanced = balanced / balanced.std(axis=0, ddof=0)
        triplets = context["triplets"]
        names = read_names(pool["embedding_dir"].parent / "candidate_order.txt") if (pool["embedding_dir"].parent / "candidate_order.txt").exists() else sorted(p.name for p in pool["embedding_dir"].glob("*.npy"))
        if pool["pool"] == "archived_swiss":
            order = CP17E / "epsilon" / "sample" / "candidate_order.txt"
            names = read_names(order) if order.exists() else sorted(p.name for p in pool["embedding_dir"].glob("*.npy"))
        views = [load_embedding(pool["embedding_dir"] / name) for name in names]
        endpoints = {
            "balanced": balanced,
            "arc_length": arc,
            "height": height,
        }
        candidate_hits = {}
        usable = {}
        for endpoint, reference in endpoints.items():
            usable[endpoint] = usable_mask(reference, triplets)
            candidate_hits[endpoint] = np.vstack([hits(reference, view, triplets, usable[endpoint]) for view in views])
            summary = summarize(endpoint, candidate_hits[endpoint], usable[endpoint])
            summary.update({"pool": pool["pool"], "dataset": pool["dataset"], "data_seed": pool["data_seed"], "who": "candidates"})
            summary.update(neighbor_summary(reference, views))
            rows.append(summary)
        for method in METHODS:
            for condition in ("unrestricted", "rashomon"):
                aggregates = load_condition(pool, method, condition)
                if not aggregates:
                    relation_rows.append({
                        "pool": pool["pool"],
                        "method": method,
                        "condition": condition,
                        "status": "unevaluated",
                    })
                    continue
                for endpoint, reference in endpoints.items():
                    recovered = np.vstack([hits(reference, view, triplets, usable[endpoint]) for view in aggregates])
                    if method == "sun_refit":
                        agreed = recovered.sum(axis=0) >= 2
                    else:
                        agreed = recovered[0]
                    used = agreed[usable[endpoint]]
                    candidate_used = candidate_hits[endpoint][:, usable[endpoint]]
                    all_correct = candidate_used.all(axis=0)
                    none_correct = ~candidate_used.any(axis=0)
                    relation_rows.append({
                        "pool": pool["pool"],
                        "dataset": pool["dataset"],
                        "data_seed": pool["data_seed"],
                        "method": method,
                        "condition": condition,
                        "endpoint": endpoint,
                        "status": "ok",
                        "n_seeds": len(aggregates),
                        "fraction_recovered_by_consensus": float(used.mean()),
                        "fraction_of_unshared_triplets_recovered": float(used[none_correct].mean()) if none_correct.any() else float("nan"),
                        "fraction_of_universal_triplets_lost": float((~used)[all_correct].mean()) if all_correct.any() else float("nan"),
                    })
        log(f"geometry {pool['pool']}")
    pd.DataFrame(rows).to_csv(WORK / "shared_errors_candidates.csv", index=False)
    relations = pd.DataFrame(relation_rows)
    relations.to_csv(WORK / "shared_errors_consensus.csv", index=False)
    gained = []
    ok = relations[relations.status.eq("ok")]
    for (pool, method, endpoint), group in ok.groupby(["pool", "method", "endpoint"]):
        full = group[group.condition.eq("unrestricted")]
        restricted = group[group.condition.eq("rashomon")]
        if full.empty or restricted.empty:
            continue
        # Pairwise relationship gains need the masks, so recompute the two boolean vectors.
        gained.append({
            "pool": pool,
            "method": method,
            "endpoint": endpoint,
            "unrestricted_accuracy": float(full.iloc[0].fraction_recovered_by_consensus),
            "rashomon_accuracy": float(restricted.iloc[0].fraction_recovered_by_consensus),
            "rashomon_minus_unrestricted": float(restricted.iloc[0].fraction_recovered_by_consensus - full.iloc[0].fraction_recovered_by_consensus),
        })
    # Exact gained and lost counts need the boolean vectors. Compute them here.
    detail = []
    for pool in pools():
        context = context_for(pool)
        latent = context["latent"]
        endpoints = {
            "balanced": latent / latent.std(axis=0, ddof=0),
            "arc_length": context["arc"],
            "height": latent[:, 1],
        }
        triplets = context["triplets"]
        for method in ("comds", "concat_pca", "averaged_distance_mds", "procrustes_gpa", "sun_refit", "metaspec_umap", "locomds_fixed", "locomds_tuned"):
            full = load_condition(pool, method, "unrestricted")
            restricted = load_condition(pool, method, "rashomon")
            if not full or not restricted:
                continue
            for endpoint, reference in endpoints.items():
                mask = usable_mask(reference, triplets)
                def agreed(views):
                    recovered = np.vstack([hits(reference, view, triplets, mask) for view in views])
                    if method == "sun_refit":
                        return recovered.sum(axis=0) >= 2
                    return recovered[0]
                before = agreed(full)
                after = agreed(restricted)
                used = mask
                detail.append({
                    "pool": pool["pool"],
                    "method": method,
                    "endpoint": endpoint,
                    "gained_after_restriction": int((~before & after & used).sum()),
                    "lost_after_restriction": int((before & ~after & used).sum()),
                    "kept": int((before & after & used).sum()),
                    "still_missed": int((~before & ~after & used).sum()),
                    "n_usable": int(used.sum()),
                })
    pd.DataFrame(detail).to_csv(WORK / "shared_errors_restriction.csv", index=False)
    log(f"geometry rows {len(rows)} restriction comparisons {len(detail)}")


if __name__ == "__main__":
    main()
