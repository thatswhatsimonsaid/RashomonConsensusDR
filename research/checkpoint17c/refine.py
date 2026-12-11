"""Matched-pool adaptation of experiment_2.py, plus the released cutoff baseline.

The scoring arithmetic and the refit constructor follow the released script.
The member list is supplied explicitly. The released script is not edited.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path("/agent/repos/RashomonConsensusDR/research/checkpoint17c")


def large_graph(x: np.ndarray, seed: int, work: Path) -> np.ndarray:
    path = work / "large_NN_graphs" / f"swiss400_large_NN_graph_{seed}.npy"
    if path.exists():
        return np.load(path)
    import pacmap

    path.parent.mkdir(parents=True, exist_ok=True)
    model = pacmap.PaCMAP(n_neighbors=50, random_state=seed)
    model.fit(x, save_pairs=True)
    np.save(path, model.pair_neighbors)
    return model.pair_neighbors


def select_edges(embeddings: list[np.ndarray], graph: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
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
    score = robust + location
    frame = pd.DataFrame({"score": score, "x": graph[:, 0], "y": graph[:, 1]})
    chosen = frame.groupby("x", group_keys=False).apply(lambda group: group.nsmallest(10, "score"))
    if "x" not in chosen.columns:
        raise RuntimeError("groupby dropped the source index; pandas behavior differs from 2.2.3")
    return chosen[["x", "y"]].to_numpy(), frame


def refit(x: np.ndarray, edges: np.ndarray, seed: int) -> np.ndarray:
    from parampacmap import parampacmap
    from parampacmap import utils

    y = np.zeros(x.shape[0], dtype=np.int64)
    model = parampacmap.ParamPaCMAP(
        n_components=2,
        model_dict={
            "backbone": "ANN",
            "layer_size": [100, 100, 100],
            "activation": "relu",
            "n_classes": int(len(np.unique(y))),
        },
        weight_schedule=parampacmap.pacmap_weight_schedule,
        const_schedule=None,
        loss_coeffs=[1, 1, 1],
        num_workers=12,
        use_ns_loader=True,
        label_weight=0,
        seed=seed,
        task_type="pca",
    )
    _neighbors, pair_mn, pair_fp, _tree = utils.data.generate_pair(
        x.astype(np.float32),
        n_neighbors=10,
        n_MN=5,
        n_FP=20,
        pair_neighbors=edges,
    )
    model.pair_neighbors = edges
    model.pair_MN = pair_mn
    model.pair_FP = pair_fp
    model._pairs_saved = True
    return np.asarray(model.fit_transform(x.astype(np.float32), np.zeros((x.shape[0], 2), dtype=np.int64)))


def load_members(work: Path, names: list[str]) -> list[np.ndarray]:
    directory = work / "embeddings" / "swiss400" / "pacmap" / "pca"
    return [np.load(directory / name).astype(np.float64) for name in names]


def run_arm(name: str, members: list[str], x: np.ndarray, graph: np.ndarray, work: Path, seeds: list[int]) -> None:
    out_dir = work / "refits" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "edges.npy").exists() and all((out_dir / f"seed_{seed}.npy").exists() for seed in seeds):
        print(f"exists {name}", flush=True)
        return
    edges, scores = select_edges(load_members(work, members), graph)
    np.save(out_dir / "edges.npy", edges)
    scores.to_csv(out_dir / "edge_scores.csv", index=False)
    (out_dir / "members.txt").write_text("\n".join(members) + "\n")
    for seed in seeds:
        started = time.perf_counter()
        embedding = refit(x, edges, seed)
        np.save(out_dir / f"seed_{seed}.npy", embedding)
        elapsed = time.perf_counter() - started
        with (work / "refine_log.jsonl").open("a") as handle:
            handle.write(json.dumps({"arm": name, "seed": seed, "seconds": elapsed, "n_edges": int(len(edges))}) + "\n")
        print(f"refit {name} seed {seed} in {elapsed:.1f}s edges {len(edges)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["graphs", "cutoff", "matched", "ambient"], required=True)
    args = parser.parse_args()
    work = HERE / "work"
    x = np.loadtxt(work / "X.csv", delimiter=",")
    if args.arm == "graphs":
        for seed in (0, 1, 2):
            graph = large_graph(x, seed, work)
            print(f"graph seed {seed} edges {len(graph)}", flush=True)
        return
    graph = np.load(work / "large_NN_graphs" / "swiss400_large_NN_graph_2.npy")
    if args.arm == "ambient":
        original = np.load(work / "generated_pairs" / "swiss400_pair_neighbors_2.npy")
        out_dir = work / "refits" / "ambient"
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "edges.npy", original)
        for seed in (0, 1, 2):
            if (out_dir / f"seed_{seed}.npy").exists():
                print(f"exists ambient {seed}", flush=True)
                continue
            started = time.perf_counter()
            embedding = refit(x, original, seed)
            np.save(out_dir / f"seed_{seed}.npy", embedding)
            elapsed = time.perf_counter() - started
            with (work / "refine_log.jsonl").open("a") as handle:
                handle.write(json.dumps({"arm": "ambient", "seed": seed, "seconds": elapsed}) + "\n")
            print(f"refit ambient seed {seed} in {elapsed:.1f}s", flush=True)
        return
    names = (work / ("cutoff_members.txt" if args.arm == "cutoff" else "primary_members.txt")).read_text().split()
    if len(names) < 2:
        (work / "refits" / args.arm).mkdir(parents=True, exist_ok=True)
        (work / "refits" / args.arm / "SKIPPED.txt").write_text(
            f"{args.arm} has {len(names)} members. The released scorer needs a pool of embeddings.\n"
        )
        print(f"skip {args.arm}: {len(names)} members", flush=True)
        return
    run_arm(args.arm, names, x, graph, work, [0, 1, 2])


if __name__ == "__main__":
    main()
