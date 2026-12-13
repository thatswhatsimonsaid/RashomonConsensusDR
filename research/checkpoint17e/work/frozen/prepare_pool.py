"""Native-loss membership, subsets, and diversity. No latent scores.

PaCMAP uses the terminal weights on seed-0 pairs. UMAP and InfoNCE use the
released record functions on the same pairs. InfoNCE membership uses the
trainer temperature 0.5. Temperature 1.0 is stored and does not choose members.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/agent/repos/RashomonConsensusDR/redr")
sys.path.insert(0, "/agent/repos/RashomonConsensusDR/research/checkpoint17a")
sys.path.insert(0, "/home/ubuntu/RashomonDR/code/scripts")

from evaluate_native_objective import terminal_native, trainer_component  # noqa: E402
from evaluation import record_infonce_loss, record_loss_umap  # noqa: E402
from redr.diversity import (  # noqa: E402
    pairwise_distance_disagreement,
    pairwise_neighborhood_overlap,
    pairwise_procrustes,
)

from lib import (  # noqa: E402
    DATA_SEEDS,
    EPSILONS,
    TRAIN_SEEDS,
    WEIGHTS,
    candidate_name,
    epsilon_label,
    mean_off_diagonal,
    multiplicative,
    write_names,
)


def scalar_parts(nn: np.ndarray, fp: np.ndarray) -> float:
    return float(np.mean(nn) + np.mean(fp))


def objective_loss(objective: str, embedding: np.ndarray, pairs: dict[str, np.ndarray], n: int, temperature: float) -> float:
    if objective == "pacmap":
        nn = trainer_component(embedding, pairs["nn"], 10, "nn")
        fp = trainer_component(embedding, pairs["fp"], 20, "fp")
        return terminal_native(nn, fp, 0.0)
    if objective == "umap":
        nn, _mn, fp = record_loss_umap(embedding, pairs["nn"], pairs["mn"], pairs["fp"], n)
        return scalar_parts(nn, fp)
    nn, _mn, fp = record_infonce_loss(
        embedding, pairs["nn"], pairs["mn"], pairs["fp"], n, temperature=temperature
    )
    return scalar_parts(nn, fp)


def load_pairs(pair_dir: Path, seed: int) -> dict[str, np.ndarray]:
    return {
        "nn": np.load(pair_dir / f"pair_neighbors_{seed}.npy"),
        "mn": np.load(pair_dir / f"pair_MNs_{seed}.npy"),
        "fp": np.load(pair_dir / f"pair_FPs_{seed}.npy"),
    }


def write_subsets(frame: pd.DataFrame, work: Path, data_seed: int) -> None:
    order = frame["file"].tolist()
    write_names(work / "candidate_order.txt", order)
    minimum = float(frame["native"].min())
    subset_dir = work / "subsets"
    for epsilon in EPSILONS:
        names = [row.file for row in frame.itertuples() if multiplicative(row.native, minimum, epsilon)]
        write_names(subset_dir / f"eps_{epsilon_label(epsilon)}.txt", names)
    primary = [row.file for row in frame.itertuples() if multiplicative(row.native, minimum, 0.05)]
    write_names(subset_dir / "rashomon.txt", primary)
    write_names(subset_dir / "unrestricted.txt", order)
    cutoff = frame.loc[frame["weight"] <= 0.01, "file"].tolist()
    write_names(subset_dir / "cutoff.txt", cutoff)
    k = len(primary)
    rng = np.random.default_rng(data_seed)
    draws = []
    for draw in range(10):
        picked = sorted(rng.choice(len(order), size=k, replace=False).tolist())
        names = [order[index] for index in picked]
        write_names(subset_dir / f"random_{draw:02d}.txt", names)
        draws.append(names)
    (work / "random_draws.json").write_text(json.dumps({"k": k, "generator": data_seed, "draws": draws}, indent=2) + "\n")


def diversity_for(names: list[str], embeddings: dict[str, np.ndarray], work: Path, label: str) -> None:
    if len(names) < 2:
        return
    views = [embeddings[name] for name in names]
    summary = {
        "label": label,
        "count": len(names),
        "mean_procrustes": mean_off_diagonal(pairwise_procrustes(views)),
        "mean_neighborhood_overlap": mean_off_diagonal(pairwise_neighborhood_overlap(views, k=10)),
        "mean_distance_disagreement": mean_off_diagonal(pairwise_distance_disagreement(views)),
    }
    path = work / "diversity.jsonl"
    with path.open("a") as handle:
        handle.write(json.dumps(summary) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--objective", choices=["pacmap", "umap", "infonce"], default="pacmap")
    parser.add_argument("--data-seed", type=int, required=True)
    parser.add_argument("--pair-dir", type=Path, required=True)
    args = parser.parse_args()
    work = args.work
    embedding_dir = work / "embeddings"
    n = len(np.loadtxt(work / "X.csv", delimiter=","))
    pairs = {seed: load_pairs(args.pair_dir, seed) for seed in TRAIN_SEEDS}
    rows = []
    embeddings = {}
    for weight in WEIGHTS:
        for seed in TRAIN_SEEDS:
            name = candidate_name(weight, seed)
            path = embedding_dir / name
            if not path.exists():
                raise FileNotFoundError(path)
            embedding = np.load(path).astype(np.float64)
            embeddings[name] = embedding
            native = objective_loss(args.objective, embedding, pairs[0], n, 0.5)
            by_seed = [objective_loss(args.objective, embedding, pairs[item], n, 0.5) for item in TRAIN_SEEDS]
            row = {
                "file": name,
                "weight": weight,
                "seed": seed,
                "native": native,
                "loss_seed0": by_seed[0],
                "loss_seed1": by_seed[1],
                "loss_seed2": by_seed[2],
                "loss_range": float(max(by_seed) - min(by_seed)),
            }
            if args.objective == "infonce":
                row["native_temperature_1"] = objective_loss("infonce", embedding, pairs[0], n, 1.0)
            rows.append(row)
    frame = pd.DataFrame(rows).sort_values(["weight", "seed"]).reset_index(drop=True)
    minimum = float(frame["native"].min())
    frame["gap"] = frame["native"] - minimum
    frame["relative_gap"] = frame["gap"] / max(abs(minimum), 1e-8)
    frame.to_csv(work / "candidate_losses.csv", index=False)
    if (work / "diversity.jsonl").exists():
        (work / "diversity.jsonl").unlink()
    write_subsets(frame, work, args.data_seed)
    for epsilon in EPSILONS:
        label = epsilon_label(epsilon)
        names = [row.file for row in frame.itertuples() if multiplicative(row.native, minimum, epsilon)]
        diversity_for(names, embeddings, work, label)
    print(
        f"prepared {args.objective} seed {args.data_seed} "
        f"Lmin {minimum:.6g} rashomon {(work / 'subsets' / 'rashomon.txt').read_text().count(chr(10))}",
        flush=True,
    )


if __name__ == "__main__":
    main()
