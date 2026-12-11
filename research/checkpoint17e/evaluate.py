"""Score saved embeddings. Membership and method choices are already on disk.

Parameter triplets use latent column 0. Arc-length triplets use arc_length.csv
or, for the archived Swiss roll, the integral of sqrt(1+t^2) from pi.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.manifold import trustworthiness
from sklearn.metrics import adjusted_rand_score

import sys

sys.path.insert(0, "/agent/repos/RashomonConsensusDR/redr")

from redr.diversity import pairwise_neighborhood_overlap  # noqa: E402
from redr.intrinsic import coordinate_triplet_accuracy, intrinsic_recovery  # noqa: E402
from redr.metrics import continuity, distance_rank_correlation, knn_indices  # noqa: E402

from lib import load_embedding  # noqa: E402


def arc_from_t(t: np.ndarray) -> np.ndarray:
    def antiderivative(value: np.ndarray) -> np.ndarray:
        return 0.5 * (value * np.sqrt(value ** 2 + 1.0) + np.arcsinh(value))

    return antiderivative(t) - antiderivative(np.array(np.pi))


def load_context(work: Path, dataset: str, triplets: Path) -> dict:
    x = np.loadtxt(work / "X.csv", delimiter=",")
    triplet_values = np.load(triplets)
    context = {"x": x, "triplets": triplet_values, "dataset": dataset}
    latent_path = work / "latent_t_height.csv"
    if latent_path.exists():
        context["latent"] = np.loadtxt(latent_path, delimiter=",")
        arc_path = work / "arc_length.csv"
        if arc_path.exists():
            context["arc"] = np.loadtxt(arc_path, delimiter=",")
        elif dataset in {"swiss", "archived"}:
            context["arc"] = arc_from_t(context["latent"][:, 0])
    label_path = work / "labels.csv"
    if label_path.exists():
        context["labels"] = np.loadtxt(label_path, delimiter=",").astype(int)
    return context


def manifold_scores(embedding: np.ndarray, context: dict) -> dict:
    latent = context["latent"]
    triplets = context["triplets"]
    scores = intrinsic_recovery(latent, embedding, triplets)
    scores["parameter_triplet_accuracy"] = scores.pop("arc_triplet_accuracy")
    scores["arc_length_triplet_accuracy"] = coordinate_triplet_accuracy(context["arc"], embedding, triplets)
    return scores


def gaussian_scores(embedding: np.ndarray, context: dict, data_seed: int) -> dict:
    x = context["x"]
    labels = context["labels"]
    unique = np.unique(labels)
    trusts = []
    spearmans = []
    weights = []
    for label in unique:
        index = np.where(labels == label)[0]
        trusts.append(trustworthiness(x[index], embedding[index], n_neighbors=10))
        spearmans.append(distance_rank_correlation(x[index], embedding[index]))
        weights.append(len(index))
    centroids_x = np.stack([x[labels == label].mean(axis=0) for label in unique])
    centroids_z = np.stack([embedding[labels == label].mean(axis=0) for label in unique])
    neighbors = knn_indices(embedding, 10)
    purity = float(np.mean(labels[neighbors] == labels[:, None]))
    clusters = KMeans(n_clusters=3, n_init=10, random_state=data_seed).fit_predict(embedding)
    return {
        "within_cluster_trustworthiness": float(np.average(trusts, weights=weights)),
        "within_cluster_spearman": float(np.average(spearmans, weights=weights)),
        "centroid_distance_spearman": distance_rank_correlation(centroids_x, centroids_z),
        "neighborhood_purity": purity,
        "kmeans_ari": float(adjusted_rand_score(labels, clusters)),
    }


def ambient_scores(embedding: np.ndarray, context: dict) -> dict:
    x = context["x"]
    return {
        "ambient_trustworthiness": float(trustworthiness(x, embedding, n_neighbors=10)),
        "ambient_continuity": float(continuity(x, embedding, 10)),
        "ambient_neighborhood_overlap": float(pairwise_neighborhood_overlap([x, embedding], k=10)[0, 1]),
        "ambient_rank_correlation": distance_rank_correlation(x, embedding),
    }


def score_embedding(embedding: np.ndarray, context: dict, data_seed: int) -> dict:
    embedding = np.asarray(embedding, dtype=np.float64)
    if not np.isfinite(embedding).all():
        raise ValueError("embedding has a non-finite value")
    scores = ambient_scores(embedding, context)
    if "latent" in context:
        scores.update(manifold_scores(embedding, context))
    if "labels" in context:
        scores.update(gaussian_scores(embedding, context, data_seed))
    return scores


def read_record(directory: Path) -> dict:
    path = directory / "record.json"
    if path.exists():
        return json.loads(path.read_text())
    text = directory / "record.txt"
    if not text.exists():
        return {}
    record = {}
    for line in text.read_text().splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            record[parts[0]] = parts[1]
    return record


def row_for(method: str, condition: str, embedding: np.ndarray, directory: Path, context: dict, data_seed: int) -> dict:
    scores = score_embedding(embedding, context, data_seed)
    record = read_record(directory)
    scores.update({
        "method": method,
        "condition": condition,
        "status": "scored",
        "cap_hit": str(record.get("cap_hit", "")),
        "converged": str(record.get("converged", "")),
        "method_applied": str(record.get("method_applied", method)),
        "seconds": json.dumps(record.get("seconds", record.get("seconds", ""))),
    })
    return scores


def iter_outputs(output_root: Path):
    if not output_root.exists():
        return
    for method_dir in sorted(output_root.iterdir()):
        if not method_dir.is_dir():
            continue
        for condition_dir in sorted(method_dir.iterdir()):
            if condition_dir.is_dir():
                yield method_dir.name, condition_dir.name, condition_dir


def score_directory(method: str, condition: str, directory: Path, context: dict, data_seed: int) -> list[dict]:
    if (directory / "NOT_APPLICABLE").exists():
        return [{"method": method, "condition": condition, "status": "not_applicable"}]
    if (directory / "UNEVALUATED").exists():
        return [{"method": method, "condition": condition, "status": "unevaluated"}]
    rows = []
    if (directory / "kpca.csv").exists() and (directory / "umap.csv").exists():
        rows.append(row_for("metaspec_kpca", condition, load_embedding(directory / "kpca.csv"), directory, context, data_seed))
        rows.append(row_for("metaspec_umap", condition, load_embedding(directory / "umap.csv"), directory, context, data_seed))
        return rows
    if method == "metaspec":
        path = directory / "embedding.npy"
        if not path.exists():
            path = directory / "embedding.csv"
        if path.exists():
            shared = row_for("metaspec_kpca", condition, load_embedding(path), directory, context, data_seed)
            return [shared, {**shared, "method": "metaspec_umap"}]
    seed_paths = [directory / f"seed_{seed}.npy" for seed in (0, 1, 2)]
    if all(path.exists() for path in seed_paths):
        seed_rows = []
        for seed, path in enumerate(seed_paths):
            seed_rows.append(row_for(f"{method}_seed{seed}", condition, load_embedding(path), directory, context, data_seed))
        rows.extend(seed_rows)
        numeric = [key for key, value in seed_rows[0].items() if isinstance(value, float)]
        mean = {"method": method, "condition": condition, "status": "scored", "method_applied": "mean of seeds 0, 1, 2"}
        for key in numeric:
            mean[key] = float(np.mean([item[key] for item in seed_rows]))
        rows.append(mean)
        return rows
    path = directory / "embedding.npy"
    if not path.exists():
        path = directory / "embedding.csv"
    if not path.exists():
        return [{"method": method, "condition": condition, "status": "missing"}]
    rows.append(row_for(method, condition, load_embedding(path), context=context, directory=directory, data_seed=data_seed))
    return rows


def score_candidates(embedding_dir: Path, losses: pd.DataFrame, context: dict, data_seed: int) -> list[dict]:
    rows = []
    for record in losses.itertuples():
        path = embedding_dir / record.file
        scores = score_embedding(load_embedding(path), context, data_seed)
        scores.update({
            "method": "candidate",
            "condition": record.file,
            "status": "scored",
            "native": float(record.native),
            "weight": float(record.weight),
            "train_seed": int(record.seed),
            "loss_range": float(getattr(record, "loss_range", np.nan)),
        })
        rows.append(scores)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--triplets", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-seed", type=int, required=True)
    parser.add_argument("--block", required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    context = load_context(args.work, args.dataset, args.triplets)
    losses = pd.read_csv(args.work / "candidate_losses.csv")
    rows = score_candidates(args.embedding_dir, losses, context, args.data_seed)
    for method, condition, directory in iter_outputs(args.output_root):
        rows.extend(score_directory(method, condition, directory, context, args.data_seed))
    frame = pd.DataFrame(rows)
    frame.insert(0, "block", args.block)
    frame.insert(1, "dataset", args.dataset)
    frame.insert(2, "data_seed", args.data_seed)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.csv, index=False)
    print(f"wrote {args.csv} rows {len(frame)}", flush=True)


if __name__ == "__main__":
    main()
