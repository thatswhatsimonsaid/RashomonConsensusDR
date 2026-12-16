"""Reference-loss stability for the saved InfoNCE embeddings. No new training."""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import CP17E, WORK, load_embedding, log, write_json

sys.path.insert(0, "/home/ubuntu/RashomonDR/code/scripts")
from evaluation import record_infonce_loss  # noqa: E402

SEEDS = [0, 1, 2, *range(100, 117)]
CUMULATIVE = [1, 2, 3, 5, 10, 20]
PAIR_SOURCE = CP17E / "realizations" / "swiss_s44001" / "generated_pairs"
EMBEDDINGS = CP17E / "pilot" / "infonce" / "embeddings"
LOSSES = CP17E / "pilot" / "infonce" / "candidate_losses.csv"


def scalar(nn: np.ndarray, fp: np.ndarray) -> float:
    return float(np.mean(nn) + np.mean(fp))


def loss_of(embedding: np.ndarray, pairs: dict[str, np.ndarray], n: int, temperature: float) -> float:
    nn, _mn, fp = record_infonce_loss(
        embedding, pairs["nn"], pairs["mn"], pairs["fp"], n, temperature=temperature
    )
    return scalar(nn, fp)


def load_pairs(seed: int, pair_dir: Path) -> dict[str, np.ndarray]:
    return {
        "nn": np.load(pair_dir / f"pair_neighbors_{seed}.npy"),
        "mn": np.load(pair_dir / f"pair_MNs_{seed}.npy"),
        "fp": np.load(pair_dir / f"pair_FPs_{seed}.npy"),
    }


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
    log(f"infonce pairs seed {seed} in {time.perf_counter() - started:.1f}s")


def members_at(losses: np.ndarray, epsilon: float = 0.05) -> set[int]:
    minimum = float(losses.min())
    limit = minimum + epsilon * max(abs(minimum), 1e-8)
    return set(np.where(losses <= limit)[0].tolist())


def _pairwise_difference_std(matrix: np.ndarray) -> float:
    spreads = []
    for left in range(matrix.shape[1]):
        for right in range(left + 1, matrix.shape[1]):
            spreads.append(float(np.std(matrix[:, left] - matrix[:, right])))
    return float(np.median(spreads))


def jaccard(left: set[int], right: set[int]) -> float:
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


def main() -> None:
    stored = pd.read_csv(LOSSES).sort_values("file")
    names = stored.file.tolist()
    views = [load_embedding(EMBEDDINGS / name) for name in names]
    x = np.loadtxt(CP17E / "pilot" / "infonce" / "X.csv", delimiter=",")
    n = len(x)
    pair_dir = WORK / "infonce_refs"
    for seed in SEEDS:
        if seed in (0, 1, 2):
            for kind in ("pair_neighbors", "pair_MNs", "pair_FPs"):
                source = PAIR_SOURCE / f"{kind}_{seed}.npy"
                target = pair_dir / f"{kind}_{seed}.npy"
                if not target.exists():
                    pair_dir.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(source.read_bytes())
        else:
            ensure_pairs(x, seed, pair_dir)
    matrix = np.zeros((len(SEEDS), len(names)))
    matrix_t1 = np.zeros((len(SEEDS), len(names)))
    for row, seed in enumerate(SEEDS):
        pairs = load_pairs(seed, pair_dir)
        for column, view in enumerate(views):
            matrix[row, column] = loss_of(view, pairs, n, 0.5)
            matrix_t1[row, column] = loss_of(view, pairs, n, 1.0)
        log(f"infonce scored reference {seed}")
    seed0 = matrix[0]
    stored_native = stored.native.to_numpy()
    mismatch = float(np.max(np.abs(seed0 - stored_native)))
    draw_rows = []
    sets = []
    argmins = []
    for row, seed in enumerate(SEEDS):
        order = np.argsort(matrix[row], kind="mergesort")
        ranks = np.empty(len(names), dtype=int)
        ranks[order] = np.arange(1, len(names) + 1)
        chosen = members_at(matrix[row])
        sets.append(chosen)
        argmin = int(np.argmin(matrix[row]))
        argmins.append(argmin)
        for column, name in enumerate(names):
            draw_rows.append({
                "reference_seed": seed,
                "draw_index": row + 1,
                "candidate": name,
                "loss_temperature_0.5": matrix[row, column],
                "loss_temperature_1": matrix_t1[row, column],
                "rank": int(ranks[column]),
                "in_epsilon_0.05": column in chosen,
            })
    pairwise = [jaccard(left, right) for left, right in itertools.combinations(sets, 2)]
    cumulative_rows = []
    cumulative_sets = {}
    for size in CUMULATIVE:
        mean_loss = matrix[:size].mean(axis=0)
        chosen = members_at(mean_loss)
        cumulative_sets[size] = chosen
        cumulative_rows.append({
            "n_draws": size,
            "argmin": names[int(np.argmin(mean_loss))],
            "n_members": len(chosen),
            "members": ";".join(names[index] for index in sorted(chosen)),
            "loss_min": float(mean_loss.min()),
            "loss_max": float(mean_loss.max()),
        })
    frequency = np.vstack([matrix[row] <= matrix[row].min() + 0.05 * max(abs(matrix[row].min()), 1e-8) for row in range(len(SEEDS))])
    summary = {
        "temperature_for_membership": 0.5,
        "n_draws": len(SEEDS),
        "seeds": SEEDS,
        "max_abs_seed0_minus_stored_native": mismatch,
        "seed0_matches_archived_loss": mismatch < 1e-5,
        "individual_loss_std_median": float(np.median(matrix.std(axis=0))),
        "individual_loss_std_max": float(np.max(matrix.std(axis=0))),
        "pairwise_difference_std_median": _pairwise_difference_std(matrix),
        "mean_pairwise_jaccard": float(np.mean(pairwise)),
        "min_pairwise_jaccard": float(np.min(pairwise)),
        "argmin_mode": names[int(np.bincount(argmins).argmax())],
        "argmin_mode_count": int(np.bincount(argmins).max()),
        "n_unique_argmins": len(set(argmins)),
        "cumulative_10_equals_20": cumulative_sets[10] == cumulative_sets[20],
        "membership_frequency": {name: float(frequency[:, index].mean()) for index, name in enumerate(names)},
    }
    stable = (
        summary["seed0_matches_archived_loss"]
        and summary["mean_pairwise_jaccard"] >= 0.8
        and summary["cumulative_10_equals_20"]
        and summary["argmin_mode_count"] >= 16
    )
    summary["stable_for_loss_restriction"] = bool(stable)
    summary["decision"] = (
        "InfoNCE epsilon-0.05 membership is stable at the frozen rule."
        if stable
        else "InfoNCE remains unresolved for loss-restriction comparisons."
    )
    pd.DataFrame(draw_rows).to_csv(WORK / "infonce_reference_losses.csv", index=False)
    pd.DataFrame(cumulative_rows).to_csv(WORK / "infonce_cumulative.csv", index=False)
    write_json(WORK / "infonce_stability.json", summary)
    log(summary["decision"] + f" jaccard {summary['mean_pairwise_jaccard']:.3f} argmin {summary['argmin_mode_count']}/20")


if __name__ == "__main__":
    main()
