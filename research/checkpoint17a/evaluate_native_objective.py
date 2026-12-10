"""Evaluate the ParamPaCMAP training objective on archived embeddings.

This does not train and does not modify RashomonDR. The formulas are the
terminal-epoch branch of pacmap_weight_schedule and NNLoss, FPLoss, and MNLoss
in parampacmap/models/module.py. The alignment term is reported separately
and is not added into the native objective.
"""

from __future__ import annotations

import argparse
import json
import os

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rashomon_paper import alignment_penalty


def _grouped_terms(embedding: np.ndarray, pairs: np.ndarray, per_point: int, kind: str) -> np.ndarray:
    if not np.all(pairs[:, 0] == np.repeat(np.arange(embedding.shape[0]), per_point)):
        raise ValueError("pairs are not stored source-major with a fixed count")
    left = embedding[pairs[:, 0]]
    right = embedding[pairs[:, 1]]
    radius_sq = np.sum((left - right) ** 2, axis=1)
    # NNLoss/FPLoss/MNLoss: d2 = ||diff||**exponent + 1, exponent 2.
    d2 = radius_sq + 1.0
    if kind == "nn":
        term = d2 / (10.0 + d2)
    elif kind == "fp":
        term = 1.0 / (1.0 + d2)
    elif kind == "mn":
        term = d2 / (10000.0 + d2)
    else:
        raise ValueError(kind)
    return term.reshape(embedding.shape[0], per_point)


def trainer_component(embedding: np.ndarray, pairs: np.ndarray, per_point: int, kind: str) -> float:
    """Mean over points of the sum over that point's pairs. This is the reduction in NNLoss."""
    return float(np.mean(np.sum(_grouped_terms(embedding, pairs, per_point, kind), axis=1)))


def terminal_native(nn: float, fp: float, mn: float) -> float:
    """Epoch >= 200 of pacmap_weight_schedule: weights (neighbor, further, mid-near) = (1, 1, 0)."""
    return 1.0 * nn + 1.0 * fp + 0.0 * mn


def random_further_pairs(n: int, per_point: int, seed: int) -> np.ndarray:
    """One frozen draw matching FastRegressionNSDataloader: uniform indices, self allowed."""
    rng = np.random.default_rng(seed)
    targets = rng.integers(0, n, size=(n, per_point))
    sources = np.repeat(np.arange(n), per_point)
    return np.column_stack([sources, targets.reshape(-1)]).astype(np.int32)


def code_edge_score(embeddings: list[np.ndarray], graph: np.ndarray) -> np.ndarray:
    """The arithmetic in experiment_2.py. A diagnostic copy, not a replacement."""
    distances = []
    for embedding in embeddings:
        start = embedding[graph[:, 0]]
        end = embedding[graph[:, 1]]
        distances.append(np.linalg.norm(start - end, axis=1))
    stacked = np.vstack(distances)
    median = np.median(stacked, axis=0)
    mad = np.median(np.abs(stacked - median), axis=0)
    robust = 1.4826 * mad
    global_median = np.median(stacked)
    location = np.where(median > global_median, median, np.max(stacked, axis=0))
    robust = (robust - robust.min()) / (robust.max() - robust.min() + 1e-10)
    location = (location - location.min()) / (location.max() - location.min() + 1e-10)
    return robust + location


def top_edges(graph: np.ndarray, score: np.ndarray, k: int = 10) -> set[tuple[int, int]]:
    frame = pd.DataFrame({"score": score, "x": graph[:, 0], "y": graph[:, 1]})
    chosen = frame.sort_values(["x", "score"], kind="mergesort").groupby("x", sort=False).head(k)
    return set(zip(chosen["x"].astype(int), chosen["y"].astype(int)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True)
    parser.add_argument("--usps", required=True, help="USPS.npy used to train the archived embeddings")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    features = np.load(args.usps).astype(np.float64)
    pair_dir = os.path.join(args.archive, "generated_pairs")
    pairs = {}
    for seed in (0, 1):
        pairs[seed] = {
            "nn": np.load(os.path.join(pair_dir, f"USPS_pair_neighbors_{seed}.npy")),
            "mn": np.load(os.path.join(pair_dir, f"USPS_pair_MNs_{seed}.npy")),
            "fp": np.load(os.path.join(pair_dir, f"USPS_pair_FPs_{seed}.npy")),
        }
    frozen_fp = random_further_pairs(features.shape[0], 20, seed=17)
    pca_target = PCA(n_components=2).fit_transform(features)
    full_pca = {
        "raw": PCA().fit_transform(features),
        "unit_interval": PCA().fit_transform((features - features.min()) / (features.max() - features.min())),
        "standardized": PCA().fit_transform(StandardScaler().fit_transform(features)),
    }

    rows = []
    embedding_dir = os.path.join(args.archive, "embeddings", "USPS", "pacmap", "pca")
    for name in sorted(os.listdir(embedding_dir)):
        weight_s, missing_s, seed_s = name[: -len(".npy")].split("_")
        weight = float(weight_s)
        seed = int(seed_s)
        embedding = np.load(os.path.join(embedding_dir, name)).astype(np.float64)
        common = pairs[0]
        matched = pairs[seed]
        nn_common = trainer_component(embedding, common["nn"], 10, "nn")
        fp_common = trainer_component(embedding, common["fp"], 20, "fp")
        mn_common = trainer_component(embedding, common["mn"], 5, "mn")
        nn_matched = trainer_component(embedding, matched["nn"], 10, "nn")
        fp_matched = trainer_component(embedding, matched["fp"], 20, "fp")
        mn_matched = trainer_component(embedding, matched["mn"], 5, "mn")
        fp_random = trainer_component(embedding, frozen_fp, 20, "fp")
        native = terminal_native(nn_common, fp_common, mn_common)
        native_matched = terminal_native(nn_matched, fp_matched, mn_matched)
        native_random_fp = terminal_native(nn_common, fp_random, mn_common)
        rows.append(
            {
                "label_weight": weight,
                "seed": seed,
                "missing_ratio": float(missing_s),
                "nn_common": nn_common,
                "fp_saved_common": fp_common,
                "mn_common": mn_common,
                "native_terminal_common_pairs": native,
                "native_terminal_seed_matched_pairs": native_matched,
                "native_terminal_common_nn_frozen_random_fp": native_random_fp,
                "alignment_on_saved_fp": alignment_penalty(embedding, pca_target, common["fp"]),
                "alignment_on_nn": alignment_penalty(embedding, pca_target, common["nn"]),
                "weight_cutoff_member": weight <= 0.01,
            }
        )
        # Triplet PCA of this fixed embedding against rescaled copies of X.
        from evaluation import faster_centroid_triplet_eval

        labels = np.load(os.path.join(os.path.dirname(args.usps), "USPS_labels.npy"))
        for key, reference in full_pca.items():
            rows[-1][f"triplet_pca_reference_{key}"] = float(
                faster_centroid_triplet_eval(reference, embedding, labels)
            )

    frame = pd.DataFrame(rows).sort_values(["label_weight", "seed"])
    best = float(frame["native_terminal_common_pairs"].min())
    frame["absolute_gap"] = frame["native_terminal_common_pairs"] - best
    frame["relative_gap"] = frame["absolute_gap"] / max(abs(best), 1e-8)
    seed_gaps = []
    for weight, block in frame.groupby("label_weight"):
        if len(block) == 2:
            seed_gaps.append(abs(block["native_terminal_common_pairs"].iloc[0] - block["native_terminal_common_pairs"].iloc[1]))
    uncertainty = float(max(seed_gaps)) if seed_gaps else None
    for delta in (0.0, 0.01, 0.05, 0.1, 0.5, 1.0):
        frame[f"additive_member_delta_{delta}"] = frame["absolute_gap"] <= delta + 1e-8
    if uncertainty is not None:
        frame["additive_member_within_seed_gap"] = frame["absolute_gap"] <= uncertainty + 1e-8

    os.makedirs(args.out, exist_ok=True)
    frame.to_csv(os.path.join(args.out, "native_objective.csv"), index=False)

    # Last-seed graph diagnostic on the cutoff members.
    graph_dir = os.path.join(args.archive, "large_NN_graphs")
    graph0 = np.load(os.path.join(graph_dir, "USPS_large_NN_graph_0.npy"))
    graph1 = np.load(os.path.join(graph_dir, "USPS_large_NN_graph_1.npy"))
    member_embeddings = []
    for name in sorted(os.listdir(embedding_dir)):
        weight = float(name.split("_")[0])
        if weight <= 0.01:
            member_embeddings.append(np.load(os.path.join(embedding_dir, name)).astype(np.float64))
    edges0 = top_edges(graph0, code_edge_score(member_embeddings, graph0))
    edges1 = top_edges(graph1, code_edge_score(member_embeddings, graph1))
    graph_report = {
        "graphs_equal": bool(np.array_equal(graph0, graph1)),
        "identical_row_fraction": float(np.mean(np.all(graph0 == graph1, axis=1))),
        "selected_edge_count": len(edges0),
        "selected_intersection": len(edges0 & edges1),
        "selected_jaccard": len(edges0 & edges1) / len(edges0 | edges1),
        "note": "Both selections use the cutoff embeddings. experiment_2.py uses only the last seed's graph.",
    }
    with open(os.path.join(args.out, "last_seed_graph.json"), "w", encoding="utf-8") as handle:
        json.dump(graph_report, handle, indent=2)
    summary = {
        "minimum_native_terminal_common_pairs": best,
        "maximum_absolute_seed_gap": uncertainty,
        "n_candidates": int(len(frame)),
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for seed, block in frame.groupby("seed"):
        block = block.sort_values("label_weight")
        axes[0].plot(block["label_weight"], block["native_terminal_common_pairs"], marker="o", label=f"seed {seed}")
        axes[1].plot(block["label_weight"], block["alignment_on_saved_fp"], marker="o", label=f"seed {seed}")
    axes[0].axvline(0.01, color="0.4", linestyle="--", linewidth=1, label="released cutoff 0.01")
    axes[0].axhline(best, color="0.4", linestyle=":", linewidth=1)
    for axis, title, ylabel in (
        (axes[0], "Terminal PaCMAP objective, alignment excluded", "Neighbor weight 1 + further weight 1"),
        (axes[1], "PCA alignment penalty, not multiplied by λ", "Mean (1 − cosine)² on saved further pairs"),
    ):
        axis.set_xscale("symlog", linthresh=0.001)
        axis.set_xlabel("Alignment weight")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.legend()
    fig.tight_layout()
    figure_path = os.path.join(args.out, "native_objective_vs_weight.png")
    fig.savefig(figure_path, dpi=140)
    print(frame.to_string(index=False))
    print(json.dumps(summary, indent=2))
    print(json.dumps(graph_report, indent=2))


if __name__ == "__main__":
    main()
