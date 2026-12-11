"""Train one parametric UMAP or InfoNCE candidate with the released CNE constructor.

experiment_1.py passes optimizer adam, parametric True, and the loss mode.
Epochs, neighbors, and temperature stay at the CNE defaults: 200, 15, and 0.5.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

sys.path.insert(0, "/home/ubuntu/RashomonDR/code/contrastive-ne/src")

from lib import candidate_name  # noqa: E402


def train_one(x: np.ndarray, objective: str, weight: float, seed: int, work: Path) -> float:
    import cne

    out = work / "embeddings" / candidate_name(weight, seed)
    if out.exists():
        print(f"exists {out.name}", flush=True)
        return 0.0
    model = cne.CNE(
        optimizer="adam",
        parametric=True,
        loss_mode=objective,
        label_weights=weight,
        seed=seed,
        task_type="pca",
    )
    target = PCA(n_components=2).fit_transform(x).astype(np.float32)
    started = time.perf_counter()
    embedding = np.asarray(model.fit_transform(x.astype(np.float32), target), dtype=np.float64)
    elapsed = time.perf_counter() - started
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, embedding)
    np.savetxt(out.with_suffix(".csv"), embedding, delimiter=",")
    record = {
        "objective": objective,
        "weight": weight,
        "seed": seed,
        "seconds": elapsed,
        "shape": list(embedding.shape),
        "n_epochs": 200,
        "k": 15,
        "temperature": 0.5,
        "optimizer": "adam",
    }
    with (work / "train_log.jsonl").open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    print(f"trained {objective} {out.name} in {elapsed:.1f}s", flush=True)
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--objective", choices=["umap", "infonce"], required=True)
    parser.add_argument("--weight", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    x = np.loadtxt(args.work / "X.csv", delimiter=",")
    train_one(x, args.objective, args.weight, args.seed, args.work)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
