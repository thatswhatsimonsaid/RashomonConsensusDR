"""Train one parametric PaCMAP candidate. num_workers is 2.

The network, 450 epochs, and loss coefficients match Checkpoint 17C.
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

from lib import candidate_name


def ensure_pairs(x: np.ndarray, seed: int, pair_dir: Path) -> None:
    neighbor = pair_dir / f"pair_neighbors_{seed}.npy"
    if neighbor.exists():
        return
    import pacmap

    pair_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    model = pacmap.PaCMAP(random_state=seed)
    model.fit_transform(x, save_pairs=True)
    np.save(neighbor, model.pair_neighbors)
    np.save(pair_dir / f"pair_MNs_{seed}.npy", model.pair_MN)
    np.save(pair_dir / f"pair_FPs_{seed}.npy", model.pair_FP)
    print(f"pairs seed {seed} in {time.perf_counter() - started:.1f}s", flush=True)


def train_one(x: np.ndarray, weight: float, seed: int, work: Path) -> None:
    from parampacmap import parampacmap

    out = work / "embeddings" / candidate_name(weight, seed)
    if out.exists():
        print(f"exists {out.name}", flush=True)
        return
    pair_dir = work / "generated_pairs"
    ensure_pairs(x, seed, pair_dir)
    y = np.zeros(x.shape[0], dtype=np.int64)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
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
        label_weight=weight,
        num_epochs=450,
        task_type="pca",
        seed=seed,
    )
    model.pair_neighbors = np.load(pair_dir / f"pair_neighbors_{seed}.npy")
    model.pair_MN = np.load(pair_dir / f"pair_MNs_{seed}.npy")
    model.pair_FP = np.load(pair_dir / f"pair_FPs_{seed}.npy")
    model._pairs_saved = True
    target = PCA(n_components=2).fit_transform(x).astype(np.float32)
    started = time.perf_counter()
    embedding = np.asarray(model.fit_transform(x.astype(np.float32), target), dtype=np.float64)
    elapsed = time.perf_counter() - started
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, embedding)
    np.savetxt(out.with_suffix(".csv"), embedding, delimiter=",")
    record = {"weight": weight, "seed": seed, "seconds": elapsed, "shape": list(embedding.shape), "num_workers": 2}
    with (work / "train_log.jsonl").open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    print(f"trained {out.name} in {elapsed:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--weight", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    x = np.loadtxt(args.work / "X.csv", delimiter=",")
    train_one(x, args.weight, args.seed, args.work)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
