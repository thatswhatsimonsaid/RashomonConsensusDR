"""REDR diagnostic on the authors' Swiss-roll embeddings.

This is not the manuscript evaluation. Triplets are drawn once and reused.
Latent coordinates are the simulation's (t, height) before noise and scaling.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.manifold import trustworthiness

ROOT = Path("/agent/repos/RashomonConsensusDR")
sys.path.insert(0, str(ROOT))

from redr.metrics import _sample_triplets, continuity, triplet_accuracy  # noqa: E402
from redr.intrinsic import intrinsic_recovery  # noqa: E402


def embeddings(directory: Path) -> list[tuple[str, np.ndarray]]:
    order = (directory / "inputs" / "order.txt").read_text().splitlines()
    items = [
        (name, np.loadtxt(directory / "inputs" / f"{name}.csv", delimiter=","))
        for name in order
    ]
    items.extend([
        ("CoMDS", np.loadtxt(directory / "comds.csv", delimiter=",")),
        ("LoCoMDS", np.loadtxt(directory / "locomds.csv", delimiter=",")),
        ("Meta-Spec (kPCA)", np.loadtxt(directory / "metaspec_kpca.csv", delimiter=",")),
        ("Meta-Spec (UMAP)", np.loadtxt(directory / "metaspec_umap.csv", delimiter=",")),
        ("Multi-SNE", np.loadtxt(directory / "multisne.csv", delimiter=",")),
    ])
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--n-triplets", type=int, default=4000)
    args = parser.parse_args()
    directory = Path(args.dir)
    ambient = np.loadtxt(directory / "X.csv", delimiter=",")
    latent = np.loadtxt(directory / "latent_t_height.csv", delimiter=",")
    triplets = _sample_triplets(len(latent), args.n_triplets, np.random.default_rng(331))
    rows = []
    for name, emb in embeddings(directory):
        recovery = intrinsic_recovery(latent, emb, triplets=triplets, k=args.k)
        row = {"method": name, **recovery}
        row["ambient_trustworthiness"] = float(trustworthiness(ambient, emb, n_neighbors=args.k))
        row["ambient_continuity"] = continuity(ambient, emb, args.k)
        row["ambient_triplet"] = triplet_accuracy(ambient, emb, triplets=triplets)
        rows.append(row)
        print(name, row["intrinsic_triplet_balanced"], row["ambient_trustworthiness"])
    frame = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(args.out, "triplets", len(triplets))


if __name__ == "__main__":
    main()
