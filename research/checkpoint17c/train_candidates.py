"""Train Sun's parametric PaCMAP candidates. RashomonDR is imported, not edited.

One process trains one (alignment weight, seed) pair. Pair files are shared
across weights and are created once per seed by nonparametric PaCMAP.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA

ROOT = Path("/agent/repos/RashomonConsensusDR/research/checkpoint17c")


def weight_token(weight: float) -> str:
    return format(weight, ".10g")


def ensure_pairs(x: np.ndarray, seed: int, pair_dir: Path) -> None:
    neighbor = pair_dir / f"swiss400_pair_neighbors_{seed}.npy"
    if neighbor.exists():
        return
    import pacmap

    pair_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    model = pacmap.PaCMAP(random_state=seed)
    model.fit_transform(x, save_pairs=True)
    np.save(neighbor, model.pair_neighbors)
    np.save(pair_dir / f"swiss400_pair_MNs_{seed}.npy", model.pair_MN)
    np.save(pair_dir / f"swiss400_pair_FPs_{seed}.npy", model.pair_FP)
    print(f"pairs seed {seed} in {time.perf_counter() - started:.1f}s", flush=True)


def train_one(x: np.ndarray, weight: float, seed: int, work: Path) -> None:
    from parampacmap import parampacmap

    token = weight_token(weight)
    out = work / "embeddings" / "swiss400" / "pacmap" / "pca" / f"{token}_0.9_{seed}.npy"
    if out.exists():
        print(f"exists {out.name}", flush=True)
        return
    pair_dir = work / "generated_pairs"
    ensure_pairs(x, seed, pair_dir)
    y = np.zeros(x.shape[0], dtype=np.int64)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    missing = y.copy()
    drop = np.random.choice(len(y), int(0.9 * len(y)), replace=False)
    missing[drop] = -1
    missing_dir = work / "missing_labels"
    missing_dir.mkdir(parents=True, exist_ok=True)
    np.save(missing_dir / f"swiss400_0.9_missing_labels_{seed}.npy", missing)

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
        label_weight=weight,
        num_epochs=450,
        task_type="pca",
        seed=seed,
    )
    model.pair_neighbors = np.load(pair_dir / f"swiss400_pair_neighbors_{seed}.npy")
    model.pair_MN = np.load(pair_dir / f"swiss400_pair_MNs_{seed}.npy")
    model.pair_FP = np.load(pair_dir / f"swiss400_pair_FPs_{seed}.npy")
    model._pairs_saved = True
    target = PCA(n_components=2).fit_transform(x).astype(np.float32)
    started = time.perf_counter()
    embedding = model.fit_transform(x.astype(np.float32), target)
    elapsed = time.perf_counter() - started
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.asarray(embedding))
    record = {
        "weight": weight,
        "seed": seed,
        "seconds": elapsed,
        "shape": list(np.asarray(embedding).shape),
        "file": out.name,
    }
    log = work / "train_log.jsonl"
    with log.open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    print(f"trained {out.name} in {elapsed:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument("--weight", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    x = np.loadtxt(args.work / "X.csv", delimiter=",")
    train_one(x, args.weight, args.seed, args.work)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
