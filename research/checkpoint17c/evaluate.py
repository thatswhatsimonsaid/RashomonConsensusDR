"""Score every saved embedding on one frozen triplet set.

The oracle row is the candidate with the highest balanced intrinsic triplet
accuracy. It is identified here, after the Rashomon subset and the LoCoMDS
cell have already been chosen.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.manifold import trustworthiness

ROOT = Path("/agent/repos/RashomonConsensusDR")
HERE = ROOT / "research" / "checkpoint17c"
sys.path.insert(0, str(ROOT / "redr"))

from redr.intrinsic import intrinsic_recovery  # noqa: E402
from redr.metrics import _sample_triplets, continuity, lcmc  # noqa: E402

sys.path.insert(0, str(ROOT / "research" / "checkpoint17a"))
from evaluate_native_objective import terminal_native, trainer_component  # noqa: E402


def author_ks(n: int) -> list[int]:
    grid = np.round(10 ** np.linspace(1, np.log10(n * 0.7), 7)).astype(int)
    values: list[int] = []
    for k in [1, 2, 5, *grid.tolist()]:
        k = int(k)
        if k not in values and 1 <= k < n:
            values.append(k)
    return values


def max_adjusted_lcmc(x: np.ndarray, z: np.ndarray, ks: list[int]) -> float:
    return float(max(lcmc(x, z, k) for k in ks))


def native_loss(embedding: np.ndarray, pairs: dict) -> float:
    return terminal_native(
        trainer_component(embedding, pairs["nn"], 10, "nn"),
        trainer_component(embedding, pairs["fp"], 20, "fp"),
        trainer_component(embedding, pairs["mn"], 5, "mn"),
    )


def score_one(name: str, group: str, embedding: np.ndarray, ambient: np.ndarray, latent: np.ndarray, triplets: np.ndarray, ks: list[int], pairs: dict) -> dict:
    recovery = intrinsic_recovery(latent, embedding, triplets=triplets, k=10)
    return {
        "name": name,
        "group": group,
        **recovery,
        "ambient_trustworthiness": float(trustworthiness(ambient, embedding, n_neighbors=10)),
        "ambient_continuity": float(continuity(ambient, embedding, 10)),
        "adjusted_lcmc_max": max_adjusted_lcmc(ambient, embedding, ks),
        "native": native_loss(embedding, pairs),
    }


def main() -> None:
    work = HERE / "work"
    ambient = np.loadtxt(work / "X.csv", delimiter=",")
    latent = np.loadtxt(work / "latent_t_height.csv", delimiter=",")
    losses = pd.read_csv(work / "candidate_losses.csv")
    triplets = _sample_triplets(len(latent), 4000, np.random.default_rng(331))
    np.save(work / "evaluation_triplets.npy", triplets)
    ks = author_ks(len(ambient))
    (work / "adjusted_lcmc_ks.json").write_text(json.dumps(ks) + "\n")
    pair_dir = work / "generated_pairs"
    pairs = {
        "nn": np.load(pair_dir / "swiss400_pair_neighbors_0.npy"),
        "mn": np.load(pair_dir / "swiss400_pair_MNs_0.npy"),
        "fp": np.load(pair_dir / "swiss400_pair_FPs_0.npy"),
    }
    rows = []
    directory = work / "embeddings" / "swiss400" / "pacmap" / "pca"
    for row in losses.itertuples():
        embedding = np.load(directory / row.file)
        scored = score_one(
            f"pacmap_w{row.weight:g}_s{row.seed}",
            "candidate",
            embedding,
            ambient,
            latent,
            triplets,
            ks,
            pairs,
        )
        scored["native"] = float(row.native)
        scored["weight"] = float(row.weight)
        scored["seed"] = int(row.seed)
        scored["primary_member"] = bool(row.primary_member)
        rows.append(scored)
    for arm in ("cutoff", "matched", "ambient"):
        arm_dir = work / "refits" / arm
        if (arm_dir / "SKIPPED.txt").exists():
            continue
        for seed in (0, 1, 2):
            path = arm_dir / f"seed_{seed}.npy"
            if not path.exists():
                continue
            scored = score_one(f"{arm}_s{seed}", arm, np.load(path), ambient, latent, triplets, ks, pairs)
            rows.append(scored)
    consensus = work / "consensus"
    for name, group in (
        ("comds", "consensus"),
        ("locomds_tuned", "consensus"),
        ("locomds_fixed", "consensus"),
        ("locomds_adapted", "consensus"),
    ):
        path = consensus / f"{name}.csv"
        if path.exists():
            rows.append(score_one(name, group, np.loadtxt(path, delimiter=","), ambient, latent, triplets, ks, pairs))
    frame = pd.DataFrame(rows)
    candidates = frame[frame["group"] == "candidate"].copy()
    oracle_index = candidates["intrinsic_triplet_balanced"].idxmax()
    frame["oracle"] = False
    frame.loc[oracle_index, "oracle"] = True
    frame.to_csv(work / "evaluation.csv", index=False)
    print(frame[["name", "intrinsic_triplet_balanced", "ambient_trustworthiness", "adjusted_lcmc_max"]].to_string(index=False))
    print("oracle", frame.loc[oracle_index, "name"])


if __name__ == "__main__":
    main()
