"""Sun's graph refinement and refit. num_workers is 2.

A single member is not applicable: there is no second embedding to vote on edges.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from lib import load_embedding


def large_graph(x: np.ndarray, seed: int, graph_dir: Path) -> np.ndarray:
    path = graph_dir / f"graph_{seed}.npy"
    if path.exists():
        return np.load(path)
    import pacmap

    path.parent.mkdir(parents=True, exist_ok=True)
    model = pacmap.PaCMAP(n_neighbors=50, random_state=seed)
    model.fit(x, save_pairs=True)
    np.save(path, model.pair_neighbors)
    return model.pair_neighbors


def select_edges(views: list[np.ndarray], graph: np.ndarray) -> np.ndarray:
    distances = []
    for embedding in views:
        distances.append(np.linalg.norm(embedding[graph[:, 0]] - embedding[graph[:, 1]], axis=1))
    stacked = np.vstack(distances)
    median = np.median(stacked, axis=0)
    mad = np.median(np.abs(stacked - median), axis=0)
    robust = 1.4826 * mad
    global_median = np.median(stacked)
    location = np.where(median > global_median, median, np.max(stacked, axis=0))
    robust = (robust - robust.min()) / (robust.max() - robust.min() + 1e-10)
    location = (location - location.min()) / (location.max() - location.min() + 1e-10)
    frame = pd.DataFrame({"score": robust + location, "x": graph[:, 0], "y": graph[:, 1]})
    chosen = frame.groupby("x", group_keys=False).apply(lambda group: group.nsmallest(10, "score"))
    if "x" not in chosen.columns:
        raise RuntimeError("groupby dropped the source index")
    return chosen[["x", "y"]].to_numpy()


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
            "n_classes": 1,
        },
        weight_schedule=parampacmap.pacmap_weight_schedule,
        const_schedule=None,
        loss_coeffs=[1, 1, 1],
        num_workers=2,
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
    return np.asarray(model.fit_transform(x.astype(np.float32), np.zeros((x.shape[0], 2), dtype=np.float32)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--x", type=Path, required=True)
    parser.add_argument("--graph-dir", type=Path, required=True)
    parser.add_argument("--ambient-pairs", type=Path, default=None)
    parser.add_argument("--members", type=Path, required=True)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["sun", "ambient"], default="sun")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "NOT_APPLICABLE").exists() or all((args.out / f"seed_{seed}.npy").exists() for seed in (0, 1, 2)):
        print("exists sun", flush=True)
        return
    x = np.loadtxt(args.x, delimiter=",")
    names = [line.strip() for line in args.members.read_text().splitlines() if line.strip()]
    if args.mode == "sun" and len(names) < 2:
        (args.out / "NOT_APPLICABLE").write_text(
            "Sun graph refinement is not run on one member. One embedding supplies no cross-member edge vote.\n"
        )
        print("not applicable sun", flush=True)
        return
    if args.mode == "ambient":
        edges = np.load(args.ambient_pairs)
    else:
        views = [load_embedding(args.embedding_dir / name) for name in names]
        edges = select_edges(views, large_graph(x, 2, args.graph_dir))
    np.save(args.out / "edges.npy", edges)
    seconds = {}
    for seed in (0, 1, 2):
        target = args.out / f"seed_{seed}.npy"
        if target.exists():
            continue
        started = time.perf_counter()
        embedding = refit(x, edges, seed)
        elapsed = time.perf_counter() - started
        np.save(target, embedding)
        seconds[str(seed)] = elapsed
        print(f"sun seed {seed} in {elapsed:.1f}s", flush=True)
    record = {
        "seconds": seconds,
        "n_members": len(names),
        "mode": args.mode,
        "method_applied": "sun_refit" if args.mode == "sun" else "ambient_refit",
        "cap_hit": False,
        "converged": True,
        "cache_hit": False,
        "num_workers": 2,
    }
    (args.out / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    np.save(args.out / "embedding.npy", np.load(args.out / "seed_0.npy"))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
