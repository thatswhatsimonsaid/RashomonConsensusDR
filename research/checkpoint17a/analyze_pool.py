"""Score a RashomonDR candidate directory with the authors' functions.

This script does not train. It reads embeddings written by experiment_1.py
and experiment_2.py and calls evaluation.py from the unmodified checkout.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import procrustes


def _scalar_losses(embedding, pair_neighbors, pair_mns, pair_fps, n):
    from evaluation import record_loss_pacmap

    nn, mn, fp = record_loss_pacmap(
        embedding,
        pair_neighbors.astype(np.int32),
        pair_mns.astype(np.int32),
        pair_fps.astype(np.int32),
        n,
    )
    return float(np.mean(nn)), float(np.mean(mn)), float(np.mean(fp))


def _procrustes(a, b):
    _, _, disparity = procrustes(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    return float(disparity)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scripts", required=True, help="RashomonDR code/scripts directory")
    parser.add_argument("--results", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--dataset", default="USPS")
    parser.add_argument("--method", default="pacmap")
    parser.add_argument("--cutoff", type=float, default=0.01)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    sys.path.insert(0, args.scripts)
    os.environ["DATA_DIR"] = args.data_dir
    os.environ["RESULTS_DIR"] = args.results
    from data import data_prep
    from evaluation import faster_centroid_triplet_eval, faster_knn_eval_series
    from sklearn.decomposition import PCA

    X, y = data_prep(args.dataset)
    y = np.asarray(y).astype(np.int64).ravel()
    # experiment_1_metrics.py fits PCA() with the default component count.
    X_pca = PCA().fit_transform(X)
    rows = []
    embeddings = {}
    root = os.path.join(args.results, "embeddings", args.dataset, args.method)
    for task in sorted(os.listdir(root)):
        task_dir = os.path.join(root, task)
        if not os.path.isdir(task_dir):
            continue
        for name in sorted(os.listdir(task_dir)):
            if not name.endswith(".npy"):
                continue
            weight_s, missing_s, seed_s = name[: -len(".npy")].split("_")
            weight = float(weight_s)
            seed = int(seed_s)
            embedding = np.load(os.path.join(task_dir, name))
            pair_neighbors = np.load(
                os.path.join(args.results, "generated_pairs", f"{args.dataset}_pair_neighbors_{seed}.npy")
            )
            pair_mns = np.load(
                os.path.join(args.results, "generated_pairs", f"{args.dataset}_pair_MNs_{seed}.npy")
            )
            pair_fps = np.load(
                os.path.join(args.results, "generated_pairs", f"{args.dataset}_pair_FPs_{seed}.npy")
            )
            nn, mn, fp = _scalar_losses(embedding, pair_neighbors, pair_mns, pair_fps, X.shape[0])
            triplet = float(faster_centroid_triplet_eval(X_pca, embedding, y))
            knn_series = [float(value) for value in faster_knn_eval_series(embedding, y)]
            knn = knn_series[4]
            key = (task, weight, seed)
            embeddings[key] = embedding
            rows.append(
                {
                    "dataset": args.dataset,
                    "method": args.method,
                    "task": task,
                    "label_weight": weight,
                    "missing_ratio": float(missing_s),
                    "seed": seed,
                    "nn_loss_mean": nn,
                    "mn_loss_mean": mn,
                    "fp_loss_mean": fp,
                    "recorded_sum": nn + mn + fp,
                    "triplet_pca": triplet,
                    "fast_knn_k15": knn,
                    "fast_knn_series": json.dumps(knn_series),
                    "label_weight_cutoff_member": weight <= args.cutoff,
                    "file": name,
                }
            )

    frame = pd.DataFrame(rows)
    disparities = []
    for task, block in frame.groupby("task"):
        best = block["recorded_sum"].min()
        frame.loc[block.index, "additive_gap_from_best_recorded_sum"] = block["recorded_sum"] - best
        keys = list(block.itertuples(index=False))
        for i, left in enumerate(keys):
            for right in keys[i + 1 :]:
                disparities.append(
                    {
                        "task": task,
                        "left_weight": left.label_weight,
                        "left_seed": left.seed,
                        "right_weight": right.label_weight,
                        "right_seed": right.seed,
                        "same_weight": left.label_weight == right.label_weight,
                        "procrustes_disparity": _procrustes(
                            embeddings[(task, left.label_weight, left.seed)],
                            embeddings[(task, right.label_weight, right.seed)],
                        ),
                    }
                )
    disp = pd.DataFrame(disparities)

    graph_note = {}
    graph_dir = os.path.join(args.results, "large_NN_graphs")
    if os.path.isdir(graph_dir):
        graphs = {}
        for name in sorted(os.listdir(graph_dir)):
            if name.endswith(".npy"):
                graphs[name] = np.load(os.path.join(graph_dir, name))
        names = sorted(graphs)
        graph_note["files"] = {
            name: {"shape": list(graphs[name].shape), "seed_in_name": name}
            for name in names
        }
        if len(names) >= 2:
            a, b = graphs[names[0]], graphs[names[1]]
            graph_note["pairwise"] = {
                "left": names[0],
                "right": names[1],
                "equal": bool(a.shape == b.shape and np.array_equal(a, b)),
                "fraction_identical_rows": float(np.mean(np.all(a == b, axis=1)))
                if a.shape == b.shape
                else None,
            }

    refined = []
    refined_dir = os.path.join(args.results, "common_knowledge_embeddings")
    if os.path.isdir(refined_dir):
        for name in sorted(os.listdir(refined_dir)):
            if not name.endswith(".npy"):
                continue
            # {dataset}_{method}_{task}_{missing}_{seed}.npy
            stem = name[: -len(".npy")]
            parts = stem.split("_")
            seed = int(parts[-1])
            missing = parts[-2]
            task = parts[-3]
            embedding = np.load(os.path.join(refined_dir, name))
            refined.append(
                {
                    "file": name,
                    "task": task,
                    "seed": seed,
                    "missing_ratio": float(missing),
                    "triplet_pca": float(faster_centroid_triplet_eval(X_pca, embedding, y)),
                    "fast_knn_k15": float(faster_knn_eval_series(embedding, y)[4]),
                }
            )

    os.makedirs(args.out, exist_ok=True)
    frame.to_csv(os.path.join(args.out, "candidate_scores.csv"), index=False)
    disp.to_csv(os.path.join(args.out, "procrustes_pairs.csv"), index=False)
    pd.DataFrame(refined).to_csv(os.path.join(args.out, "refined_scores.csv"), index=False)
    with open(os.path.join(args.out, "graph_comparison.json"), "w", encoding="utf-8") as handle:
        json.dump(graph_note, handle, indent=2)
    print(frame.to_string(index=False))
    if refined:
        print(pd.DataFrame(refined).to_string(index=False))


if __name__ == "__main__":
    main()
