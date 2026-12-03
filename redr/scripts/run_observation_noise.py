"""Observation noise and within-objective UMAP restarts.

The pilot is one manifold and one objective: parametric UMAP, 15 neighbors,
alignment weight 0, 200 epochs. Twenty-five seeds are optimizer restarts of
that fixed objective. They are not a uniform sample of a continuous Rashomon
set. A separate matched-budget alignment sweep uses the Appendix E weight
list from Sun, Huang, Parikh, and Rudin.

Latent coordinates score finished embeddings. They do not choose seeds,
epsilon, or weights.

    PYTHONPATH=redr python redr/scripts/run_observation_noise.py --stage prepare
    PYTHONPATH=redr python redr/scripts/run_observation_noise.py --stage train
    PYTHONPATH=redr python redr/scripts/run_observation_noise.py --stage score
    PYTHONPATH=redr python redr/scripts/run_observation_noise.py --stage summarize
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "redr"))

from redr.diversity import (  # noqa: E402
    pairwise_distance_disagreement,
    pairwise_neighborhood_overlap,
    pairwise_procrustes,
)
from redr.intrinsic import balance_axes, intrinsic_recovery  # noqa: E402
from redr.loss_validation import contrastive_draw_statistics  # noqa: E402
from redr.metrics import (  # noqa: E402
    _sample_triplets,
    continuity,
    knn_indices,
    neighborhood_preservation,
    trustworthiness,
)
from redr.observation_noise import (  # noqa: E402
    distinct_components,
    draw_replication,
    symmetrized_knn_graph,
    upper_mean,
)
from redr.comds_bridge import fit_consensus  # noqa: E402
from redr.cross_objective import quality_weights  # noqa: E402
from redr.quality_diversity import trimmed  # noqa: E402
from redr.rashomon import gibbs_weights, membership_mask  # noqa: E402
from redr.train import fit_cne, high_d_neighbors  # noqa: E402

_sklearn_trustworthiness = trustworthiness


def trustworthiness(x, z, k):  # noqa: F811
    """sklearn trustworthiness. n_neighbors is keyword-only in sklearn 1.9."""
    return float(_sklearn_trustworthiness(x, z, n_neighbors=int(k)))


def load_config(path: Path) -> dict:
    raw = yaml.safe_load(Path(path).read_text())
    raw["epsilons"] = [float(value) for value in raw["epsilons"]]
    raw["sigmas"] = [float(value) for value in raw["sigmas"]]
    return raw


def out_dir(config: dict) -> Path:
    return REPO / config["out"]


def _relative(path: str | Path) -> str:
    candidate = Path(path)
    try:
        return str(candidate.relative_to(REPO))
    except ValueError:
        return str(candidate)


def sigma_tag(sigma: float) -> str:
    return f"{float(sigma):.2f}"


def dataset_path(root: Path, replication: int) -> Path:
    return root / "datasets" / f"rep{replication:02d}.npz"


def embedding_path(root: Path, replication: int, sigma: float, seed: int, label: float) -> Path:
    return (
        root
        / "embeddings"
        / f"rep{replication:02d}_sigma{sigma_tag(sigma)}_lam{label:.3f}_seed{seed:02d}.npy"
    )


def prepare(config: dict) -> pd.DataFrame:
    root = out_dir(config)
    (root / "datasets").mkdir(parents=True, exist_ok=True)
    rows = []
    sigmas = config["sigmas"]
    for replication in range(int(config["replications"])):
        data_seed = int(config["data_seed0"]) + replication
        noise_seeds = [
            int(config["noise_seed0"]) + replication * 100 + index
            for index in range(len(sigmas))
        ]
        drawn = draw_replication(
            config["manifold"],
            int(config["n"]),
            data_seed,
            sigmas,
            noise_seeds,
            int(config["k"]),
        )
        payload = {
            "X_clean": drawn["X_clean"],
            "intrinsic": drawn["intrinsic"],
            "clean_train": drawn["clean_train"],
            "scale": np.asarray([drawn["scale"]], dtype=float),
        }
        for level in drawn["levels"]:
            tag = sigma_tag(level["sigma"])
            payload[f"X_{tag}"] = level["X"]
            payload[f"Xpca_{tag}"] = level["X_pca"]
            rows.append(
                {
                    "replication": replication,
                    "data_seed": data_seed,
                    "sigma": level["sigma"],
                    "noise_seed": level["noise_seed"],
                    "scale": drawn["scale"],
                    "edge_change_standardized": level["edge_change_standardized"],
                    "edge_change_raw": level["edge_change_raw"],
                }
            )
        np.savez(dataset_path(root, replication), **payload)
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "datasets.csv", index=False)
    return frame


def _load_level(root: Path, replication: int, sigma: float) -> dict:
    pack = np.load(dataset_path(root, replication))
    tag = sigma_tag(sigma)
    return {
        "X": pack[f"X_{tag}"],
        "X_pca": pack[f"Xpca_{tag}"],
        "intrinsic": pack["intrinsic"],
        "clean_train": pack["clean_train"],
        "scale": float(pack["scale"][0]),
    }


def _fit_one(job: dict) -> dict:
    import os

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)
    graph = symmetrized_knn_graph(job["X"], int(job["k"]))
    embedding, elapsed = fit_cne(
        job["X"],
        job["X_pca"],
        job["loss_mode"],
        int(job["seed"]),
        float(job["label"]),
        int(job["epochs"]),
        k=int(job["k"]),
        graph=graph,
        early_exaggeration=bool(job["early_exaggeration"]),
    )
    np.save(job["path"], embedding)
    return {
        "replication": job["replication"],
        "sigma": job["sigma"],
        "seed": job["seed"],
        "label": job["label"],
        "seconds": elapsed,
        "path": _relative(job["path"]),
    }


def _jobs(config: dict, root: Path, limit: int | None) -> list[dict]:
    jobs = []
    for replication in range(int(config["replications"])):
        for sigma in config["sigmas"]:
            level = _load_level(root, replication, sigma)
            for seed in range(int(config["n_seeds"])):
                path = embedding_path(root, replication, sigma, seed, float(config["lambda"]))
                jobs.append(
                    {
                        "replication": replication,
                        "sigma": float(sigma),
                        "seed": seed,
                        "label": float(config["lambda"]),
                        "X": level["X"],
                        "X_pca": level["X_pca"],
                        "k": int(config["k"]),
                        "loss_mode": config["loss_mode"],
                        "epochs": int(config["cne_epochs"]),
                        "early_exaggeration": bool(config["early_exaggeration"]),
                        "path": str(path),
                    }
                )
    pending = [job for job in jobs if not Path(job["path"]).exists()]
    if limit is not None:
        pending = pending[: int(limit)]
    return pending


def train(config: dict, workers: int, limit: int | None) -> pd.DataFrame:
    root = out_dir(config)
    (root / "embeddings").mkdir(parents=True, exist_ok=True)
    pending = _jobs(config, root, limit)
    rows = []
    if not pending:
        return pd.DataFrame(rows)
    print(f"pending {len(pending)} embeddings", flush=True)
    log_path = root / "train_log.csv"

    def _flush(new_rows: list[dict]) -> None:
        frame = pd.DataFrame(new_rows)
        if log_path.exists():
            frame = pd.concat([pd.read_csv(log_path), frame], ignore_index=True)
        frame.to_csv(log_path, index=False)

    if workers <= 1:
        for index, job in enumerate(pending, start=1):
            rows.append(_fit_one(job))
            if index % 25 == 0 or index == len(pending):
                _flush(rows)
                rows = []
                print(f"finished {index}/{len(pending)}", flush=True)
    else:
        import multiprocessing as mp

        context = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            for index, row in enumerate(pool.map(_fit_one, pending), start=1):
                rows.append(row)
                if index % 25 == 0 or index == len(pending):
                    _flush(rows)
                    rows = []
                    print(f"finished {index}/{len(pending)}", flush=True)
    return pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()


def _point_preservation(source: np.ndarray, embedding: np.ndarray, k: int) -> np.ndarray:
    left = knn_indices(source, k)
    right = knn_indices(embedding, k)
    scores = np.empty(left.shape[0], dtype=float)
    for i in range(left.shape[0]):
        scores[i] = len(set(left[i].tolist()) & set(right[i].tolist())) / k
    return scores


def _rank_disagreement(embeddings: list[np.ndarray]) -> np.ndarray:
    condensed = [pdist(np.asarray(embedding, dtype=float)) for embedding in embeddings]
    size = len(condensed)
    out = np.zeros((size, size), dtype=float)
    for i in range(size):
        for j in range(i + 1, size):
            correlation = spearmanr(condensed[i], condensed[j]).correlation
            value = 1.0 - float(correlation)
            out[i, j] = out[j, i] = value
    return out


def score(config: dict) -> pd.DataFrame:
    root = out_dir(config)
    table_path = root / "candidates.csv"
    if table_path.exists():
        rows = pd.read_csv(table_path).to_dict("records")
        done = {(int(row["replication"]), sigma_tag(row["sigma"]), int(row["seed"])) for row in rows}
    else:
        rows = []
        done = set()
    neighbor_ks = [int(value) for value in config["eval_neighborhoods"]]
    for replication in range(int(config["replications"])):
        triplets = _sample_triplets(
            int(config["n"]),
            int(config["n_triplets"]),
            np.random.default_rng(int(config["triplet_seed0"]) + replication),
        )
        repeat = _sample_triplets(
            int(config["n"]),
            int(config["n_triplets"]),
            np.random.default_rng(int(config["triplet_repeat_seed0"]) + replication),
        )
        for sigma in config["sigmas"]:
            level = _load_level(root, replication, sigma)
            neighbors = high_d_neighbors(level["X"], int(config["k"]))
            for seed in range(int(config["n_seeds"])):
                path = embedding_path(
                    root, replication, sigma, seed, float(config["lambda"])
                )
                if not path.exists() or (replication, sigma_tag(sigma), seed) in done:
                    continue
                embedding = np.load(path)
                loss_mean, loss_std = contrastive_draw_statistics(
                    embedding,
                    neighbors,
                    config["loss_mode"],
                    negative_samples=int(config["negative_samples"]),
                    n_draws=int(config["reference_draws"]),
                    base_seed=int(config["reference_seed"]),
                )
                recovery = intrinsic_recovery(level["intrinsic"], embedding, triplets, k=15)
                repeat_balanced = intrinsic_recovery(
                    level["intrinsic"], embedding, repeat, k=15
                )["intrinsic_triplet_balanced"]
                row = {
                    "replication": replication,
                    "sigma": float(sigma),
                    "seed": seed,
                    "label": float(config["lambda"]),
                    "method": config["method"],
                    "loss_mode": config["loss_mode"],
                    "reference_loss": loss_mean,
                    "reference_loss_std": loss_std,
                    "reference_loss_se": loss_std / np.sqrt(int(config["reference_draws"])),
                    "triplet_balanced_repeat": repeat_balanced,
                    "triplet_sampling_gap": abs(
                        recovery["intrinsic_triplet_balanced"] - repeat_balanced
                    ),
                    "trust_noisy_k10": trustworthiness(
                        level["X"], embedding, int(config["selection_k"])
                    ),
                    "trust_clean_k10": trustworthiness(
                        level["clean_train"], embedding, int(config["selection_k"])
                    ),
                    "trust_noisy_k15": trustworthiness(level["X"], embedding, 15),
                    "trust_clean_k15": trustworthiness(level["clean_train"], embedding, 15),
                    "continuity_noisy_k15": continuity(level["X"], embedding, 15),
                    "continuity_clean_k15": continuity(level["clean_train"], embedding, 15),
                }
                for k in neighbor_ks:
                    row[f"neighborhood_noisy_k{k}"] = neighborhood_preservation(
                        level["X"], embedding, k
                    )
                    row[f"neighborhood_clean_k{k}"] = neighborhood_preservation(
                        level["clean_train"], embedding, k
                    )
                    row[f"neighborhood_latent_k{k}"] = neighborhood_preservation(
                        balance_axes(level["intrinsic"]), embedding, k
                    )
                row.update(recovery)
                rows.append(row)
                done.add((replication, sigma_tag(sigma), seed))
                if len(rows) % 25 == 0:
                    pd.DataFrame(rows).to_csv(table_path, index=False)
                print(
                    f"scored rep {replication} sigma {sigma:.2f} seed {seed} "
                    f"loss {loss_mean:.4f} balanced {recovery['intrinsic_triplet_balanced']:.3f}",
                    flush=True,
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(table_path, index=False)
    return frame


def _pool_matrices(config: dict, root: Path, replication: int, sigma: float) -> dict:
    level = _load_level(root, replication, sigma)
    embeddings = []
    for seed in range(int(config["n_seeds"])):
        path = embedding_path(root, replication, sigma, seed, float(config["lambda"]))
        embeddings.append(np.load(path))
    return {
        "embeddings": embeddings,
        "intrinsic": level["intrinsic"],
        "procrustes": pairwise_procrustes(embeddings),
        "overlap": pairwise_neighborhood_overlap(embeddings, k=int(config["k"])),
        "distance": pairwise_distance_disagreement(embeddings),
        "rank": _rank_disagreement(embeddings),
        "point": [
            _point_preservation(balance_axes(level["intrinsic"]), embedding, int(config["k"]))
            for embedding in embeddings
        ],
    }


def _exclusive_shares(point_a: np.ndarray, point_b: np.ndarray, margin: float) -> tuple[float, float]:
    advantage_a = float(np.mean(point_a > point_b + margin))
    advantage_b = float(np.mean(point_b > point_a + margin))
    return advantage_a, advantage_b


def summarize(config: dict) -> dict:
    root = out_dir(config)
    candidates = pd.read_csv(root / "candidates.csv")
    membership_rows = []
    diversity_rows = []
    for replication in range(int(config["replications"])):
        for sigma in config["sigmas"]:
            pool = candidates[
                (candidates["replication"] == replication) & np.isclose(candidates["sigma"], sigma)
            ].sort_values("seed")
            if len(pool) != int(config["n_seeds"]):
                raise RuntimeError(
                    f"replication {replication} sigma {sigma} has {len(pool)} candidates"
                )
            matrices = _pool_matrices(config, root, replication, sigma)
            losses = pool["reference_loss"].to_numpy(dtype=float)
            kept_sets = {}
            for epsilon in config["epsilons"]:
                keep, best, tolerance = membership_mask(losses, float(epsilon))
                signature = tuple(np.flatnonzero(keep).tolist())
                kept_sets[float(epsilon)] = signature
                retained_index = np.flatnonzero(keep)
                if len(retained_index) == 0:
                    distinct = 0
                    procrustes_mean = float("nan")
                    overlap_mean = float("nan")
                    rank_mean = float("nan")
                else:
                    distinct = distinct_components(
                        matrices["procrustes"][np.ix_(retained_index, retained_index)],
                        float(config["distinct_procrustes"]),
                    )
                    procrustes_mean = upper_mean(
                        matrices["procrustes"][np.ix_(retained_index, retained_index)]
                    )
                    overlap_mean = upper_mean(
                        matrices["overlap"][np.ix_(retained_index, retained_index)]
                    )
                    rank_mean = upper_mean(
                        matrices["rank"][np.ix_(retained_index, retained_index)]
                    )
                retained = pool.iloc[retained_index]
                smaller = None
                for earlier in config["epsilons"]:
                    if earlier < float(epsilon) - 1e-15:
                        smaller = kept_sets[float(earlier)]
                new_members = [] if smaller is None else sorted(set(signature) - set(smaller))
                added_fidelity = float("nan")
                if new_members and smaller:
                    previous_best = float(
                        pool.iloc[list(smaller)]["intrinsic_triplet_balanced"].max()
                    )
                    added_best = float(
                        pool.iloc[new_members]["intrinsic_triplet_balanced"].max()
                    )
                    added_fidelity = added_best - previous_best
                membership_rows.append(
                    {
                        "replication": replication,
                        "sigma": float(sigma),
                        "epsilon": float(epsilon),
                        "n_retained": int(keep.sum()),
                        "fraction_retained": float(keep.mean()),
                        "loss_reference": best,
                        "loss_tolerance": tolerance,
                        "loss_min": float(retained["reference_loss"].min()) if len(retained) else float("nan"),
                        "loss_max": float(retained["reference_loss"].max()) if len(retained) else float("nan"),
                        "distinct_solutions": distinct,
                        "mean_procrustes": procrustes_mean,
                        "mean_neighborhood_overlap": overlap_mean,
                        "mean_neighborhood_disagreement": (
                            float("nan") if np.isnan(overlap_mean) else 1.0 - overlap_mean
                        ),
                        "mean_rank_disagreement": rank_mean,
                        "balanced_mean": float(retained["intrinsic_triplet_balanced"].mean())
                        if len(retained)
                        else float("nan"),
                        "balanced_std": float(retained["intrinsic_triplet_balanced"].std(ddof=0))
                        if len(retained)
                        else float("nan"),
                        "balanced_min": float(retained["intrinsic_triplet_balanced"].min())
                        if len(retained)
                        else float("nan"),
                        "balanced_max": float(retained["intrinsic_triplet_balanced"].max())
                        if len(retained)
                        else float("nan"),
                        "new_member_fidelity_gap": added_fidelity,
                        "membership_signature": ",".join(str(index) for index in signature),
                    }
                )
            # Pair inside the prespecified 0.05 band with the largest Procrustes gap.
            keep_band, _, _ = membership_mask(losses, 0.05)
            band_index = np.flatnonzero(keep_band)
            share_a = share_b = float("nan")
            farthest = float("nan")
            if len(band_index) >= 2:
                block = matrices["procrustes"][np.ix_(band_index, band_index)]
                flat = np.triu_indices(len(band_index), k=1)
                position = int(np.argmax(block[flat]))
                left = band_index[flat[0][position]]
                right = band_index[flat[1][position]]
                farthest = float(block[flat][position])
                share_a, share_b = _exclusive_shares(
                    matrices["point"][left],
                    matrices["point"][right],
                    float(config["point_margin"]),
                )
            diversity_rows.append(
                {
                    "replication": replication,
                    "sigma": float(sigma),
                    "loss_span": float(losses.max() - losses.min()),
                    "loss_std": float(np.std(losses)),
                    "reference_eval_std_mean": float(pool["reference_loss_std"].mean()),
                    "distinct_all": distinct_components(
                        matrices["procrustes"], float(config["distinct_procrustes"])
                    ),
                    "mean_procrustes_all": upper_mean(matrices["procrustes"]),
                    "mean_overlap_all": upper_mean(matrices["overlap"]),
                    "mean_rank_disagreement_all": upper_mean(matrices["rank"]),
                    "mean_distance_disagreement_all": upper_mean(matrices["distance"]),
                    "balanced_mean_all": float(pool["intrinsic_triplet_balanced"].mean()),
                    "balanced_std_all": float(pool["intrinsic_triplet_balanced"].std(ddof=0)),
                    "balanced_max_all": float(pool["intrinsic_triplet_balanced"].max()),
                    "arc_mean_all": float(pool["arc_triplet_accuracy"].mean()),
                    "height_mean_all": float(pool["height_triplet_accuracy"].mean()),
                    "trust_noisy_mean": float(pool["trust_noisy_k15"].mean()),
                    "trust_clean_mean": float(pool["trust_clean_k15"].mean()),
                    "triplet_sampling_gap_mean": float(pool["triplet_sampling_gap"].mean()),
                    "band_farthest_procrustes": farthest,
                    "band_exclusive_share_a": share_a,
                    "band_exclusive_share_b": share_b,
                }
            )
    membership = pd.DataFrame(membership_rows)
    diversity = pd.DataFrame(diversity_rows)
    membership.to_csv(root / "membership.csv", index=False)
    diversity.to_csv(root / "diversity_by_noise.csv", index=False)
    _figures(config, membership, diversity, root)
    gate = _gate(config, membership, diversity)
    (root / "diagnostic_gate.json").write_text(json.dumps(gate, indent=2))
    return gate


def _gate(config: dict, membership: pd.DataFrame, diversity: pd.DataFrame) -> dict:
    """Consensus runs only when the 5% band is both geometrically split and complementary.

    The rule was fixed in the study config before the pilot scores existed.
    A larger loss range, or a larger Procrustes gap without neighborhood
    complementarity, does not open the gate.
    """
    epsilon = float(config["gate_epsilon"])
    band = membership[np.isclose(membership["epsilon"], epsilon)]
    reasons = []
    opened = False
    by_sigma = []
    for sigma, group in diversity.groupby("sigma"):
        band_group = band[np.isclose(band["sigma"], sigma)]
        distinct = float(band_group["distinct_solutions"].mean())
        procrustes = float(band_group["mean_procrustes"].mean())
        share = float(
            np.minimum(group["band_exclusive_share_a"], group["band_exclusive_share_b"]).mean()
        )
        split = distinct >= float(config["gate_min_distinct"]) and procrustes >= float(
            config["gate_min_procrustes"]
        )
        complementary = share >= float(config["gate_min_exclusive_share"])
        by_sigma.append(
            {
                "sigma": float(sigma),
                "mean_distinct": distinct,
                "mean_procrustes": procrustes,
                "mean_min_exclusive_share": share,
                "split": bool(split),
                "complementary": bool(complementary),
            }
        )
        if split and complementary:
            opened = True
        elif split:
            reasons.append(
                f"sigma {float(sigma):.2f} splits geometrically but the exclusive neighborhood share stays below the gate"
            )
    if not opened and not reasons:
        reasons.append("no noise level split the 5% band into geometrically distinct solutions")
    return {"run_consensus": opened, "by_sigma": by_sigma, "reasons": reasons}


def _figures(config: dict, membership: pd.DataFrame, diversity: pd.DataFrame, root: Path) -> None:
    figure_dir = root / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    finite = membership[np.isfinite(membership["epsilon"])]
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for sigma, group in finite.groupby("sigma"):
        curve = group.groupby("epsilon")["fraction_retained"].mean()
        ax.plot(curve.index, curve.values, marker="o", label=f"sigma {sigma:.2f}")
    ax.set_xscale("symlog", linthresh=0.001)
    ax.set_xlabel("epsilon")
    ax.set_ylabel("fraction of the 25 restarts retained")
    ax.set_title("Empirical UMAP membership")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "membership_curves.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    curve = diversity.groupby("sigma")[["loss_span", "mean_procrustes_all", "balanced_std_all"]].mean()
    ax.plot(curve.index, curve["loss_span"], marker="o", label="reference-loss span")
    ax.plot(curve.index, curve["mean_procrustes_all"], marker="o", label="mean Procrustes RMSE")
    ax.plot(curve.index, curve["balanced_std_all"], marker="o", label="std of balanced triplet")
    ax.set_xlabel("sigma")
    ax.set_title("Within-objective variation")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "variation_vs_noise.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    fidelity = diversity.groupby("sigma")[
        ["balanced_mean_all", "balanced_max_all", "arc_mean_all", "height_mean_all"]
    ].mean()
    ax.plot(fidelity.index, fidelity["balanced_mean_all"], marker="o", label="mean balanced triplet")
    ax.plot(fidelity.index, fidelity["balanced_max_all"], marker="o", label="best balanced triplet")
    ax.plot(fidelity.index, fidelity["arc_mean_all"], marker="o", label="mean arc triplet")
    ax.plot(fidelity.index, fidelity["height_mean_all"], marker="o", label="mean height triplet")
    ax.set_xlabel("sigma")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Latent recovery of the 25 restarts")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "fidelity_vs_noise.png", dpi=140)
    plt.close(fig)

    # One replication, two noise levels: the lowest-loss embedding and the farthest restart.
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 6.0))
    replication = 0
    for row, sigma in enumerate((0.0, 0.40)):
        pool = pd.read_csv(root / "candidates.csv")
        pool = pool[(pool["replication"] == replication) & np.isclose(pool["sigma"], sigma)].sort_values(
            "seed"
        )
        matrices = _pool_matrices(config, root, replication, sigma)
        best = int(np.argmin(pool["reference_loss"].to_numpy()))
        distances = matrices["procrustes"][best]
        far = int(np.argmax(distances))
        level = _load_level(root, replication, sigma)
        latent = balance_axes(level["intrinsic"])
        for col, index, title in (
            (0, best, "lowest reference loss"),
            (1, far, "farthest Procrustes"),
        ):
            ax = axes[row, col]
            embedding = matrices["embeddings"][index]
            ax.scatter(embedding[:, 0], embedding[:, 1], c=latent[:, 0], s=8, cmap="viridis")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"sigma {sigma:.2f}, {title}", fontsize=9)
    fig.tight_layout()
    fig.savefig(figure_dir / "example_embeddings.png", dpi=140)
    plt.close(fig)


def _lambda_jobs(config: dict, root: Path) -> list[dict]:
    jobs = []
    replication = int(config["lambda_replication"])
    for sigma in config["lambda_sigmas"]:
        level = _load_level(root, replication, float(sigma))
        for label in config["lambda_grid"]:
            for seed in range(int(config["lambda_seeds"])):
                path = embedding_path(root, replication, float(sigma), seed, float(label))
                if path.exists():
                    continue
                jobs.append(
                    {
                        "replication": replication,
                        "sigma": float(sigma),
                        "seed": seed,
                        "label": float(label),
                        "X": level["X"],
                        "X_pca": level["X_pca"],
                        "k": int(config["k"]),
                        "loss_mode": config["loss_mode"],
                        "epochs": int(config["cne_epochs"]),
                        "early_exaggeration": bool(config["early_exaggeration"]),
                        "path": str(path),
                    }
                )
    return jobs


def train_lambda(config: dict, workers: int) -> pd.DataFrame:
    """Matched-budget alignment sweep. Scored later on the unregularized reference loss."""
    root = out_dir(config)
    (root / "embeddings").mkdir(parents=True, exist_ok=True)
    pending = _lambda_jobs(config, root)
    rows = []
    if not pending:
        return pd.DataFrame(rows)
    if workers <= 1:
        for job in pending:
            rows.append(_fit_one(job))
    else:
        import multiprocessing as mp

        context = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            for row in pool.map(_fit_one, pending):
                rows.append(row)
    frame = pd.DataFrame(rows)
    log_path = root / "lambda_train_log.csv"
    if log_path.exists() and len(frame):
        frame = pd.concat([pd.read_csv(log_path), frame], ignore_index=True)
    if len(frame):
        frame.to_csv(log_path, index=False)
    return frame


def score_lambda(config: dict) -> pd.DataFrame:
    root = out_dir(config)
    rows = []
    replication = int(config["lambda_replication"])
    triplets = _sample_triplets(
        int(config["n"]),
        int(config["n_triplets"]),
        np.random.default_rng(int(config["triplet_seed0"]) + replication),
    )
    for sigma in config["lambda_sigmas"]:
        level = _load_level(root, replication, float(sigma))
        neighbors = high_d_neighbors(level["X"], int(config["k"]))
        embeddings = []
        for label in config["lambda_grid"]:
            for seed in range(int(config["lambda_seeds"])):
                path = embedding_path(root, replication, float(sigma), seed, float(label))
                embedding = np.load(path)
                embeddings.append(embedding)
                loss_mean, loss_std = contrastive_draw_statistics(
                    embedding,
                    neighbors,
                    config["loss_mode"],
                    negative_samples=int(config["negative_samples"]),
                    n_draws=int(config["reference_draws"]),
                    base_seed=int(config["reference_seed"]),
                )
                recovery = intrinsic_recovery(level["intrinsic"], embedding, triplets, k=15)
                rows.append(
                    {
                        "replication": replication,
                        "sigma": float(sigma),
                        "seed": seed,
                        "label": float(label),
                        "reference_loss": loss_mean,
                        "reference_loss_std": loss_std,
                        "intrinsic_triplet_balanced": recovery["intrinsic_triplet_balanced"],
                        "arc_triplet_accuracy": recovery["arc_triplet_accuracy"],
                        "height_triplet_accuracy": recovery["height_triplet_accuracy"],
                    }
                )
        print(
            f"lambda sweep sigma {float(sigma):.2f} scored {len(embeddings)} embeddings",
            flush=True,
        )
    frame = pd.DataFrame(rows)
    summaries = []
    for sigma, group in frame.groupby("sigma"):
        embeddings = [
            np.load(embedding_path(root, replication, float(sigma), seed, float(label)))
            for label in config["lambda_grid"]
            for seed in range(int(config["lambda_seeds"]))
        ]
        restarts = [
            np.load(embedding_path(root, replication, float(sigma), seed, float(config["lambda"])))
            for seed in range(int(config["n_seeds"]))
        ]
        procrustes = pairwise_procrustes(embeddings)
        restart_procrustes = pairwise_procrustes(restarts)
        losses = group["reference_loss"].to_numpy(dtype=float)
        keep, _best, tolerance = membership_mask(losses, 0.05)
        retained_index = np.flatnonzero(keep)
        retained_block = procrustes[np.ix_(retained_index, retained_index)]
        retained_labels = sorted(
            {
                float(label)
                for label in config["lambda_grid"]
                for seed in range(int(config["lambda_seeds"]))
                if keep[int(config["lambda_grid"].index(label)) * int(config["lambda_seeds"]) + seed]
            }
        )
        restart_losses = pd.read_csv(root / "candidates.csv")
        restart_losses = restart_losses[
            (restart_losses["replication"] == replication)
            & np.isclose(restart_losses["sigma"], float(sigma))
        ]["reference_loss"].to_numpy(dtype=float)
        restart_keep, _restart_best, _restart_tolerance = membership_mask(restart_losses, 0.05)
        summaries.append(
            {
                "sigma": float(sigma),
                "sweep_n": int(len(group)),
                "sweep_loss_span": float(losses.max() - losses.min()),
                "sweep_loss_min": float(losses.min()),
                "sweep_loss_max": float(losses.max()),
                "sweep_tolerance_0.05": tolerance,
                "sweep_n_retained_0.05": int(keep.sum()),
                "sweep_retained_labels": ",".join(f"{value:g}" for value in retained_labels),
                "sweep_retained_distinct": distinct_components(
                    retained_block, float(config["distinct_procrustes"])
                ),
                "sweep_retained_mean_procrustes": upper_mean(retained_block),
                "sweep_distinct": distinct_components(
                    procrustes, float(config["distinct_procrustes"])
                ),
                "sweep_mean_procrustes": upper_mean(procrustes),
                "sweep_balanced_std": float(group["intrinsic_triplet_balanced"].std(ddof=0)),
                "restart_n": int(len(restart_losses)),
                "restart_loss_span": float(restart_losses.max() - restart_losses.min()),
                "restart_n_retained_0.05": int(restart_keep.sum()),
                "restart_distinct": distinct_components(
                    restart_procrustes, float(config["distinct_procrustes"])
                ),
                "restart_mean_procrustes": upper_mean(restart_procrustes),
            }
        )
    pd.DataFrame(summaries).to_csv(root / "lambda_comparison.csv", index=False)
    frame.to_csv(root / "lambda_candidates.csv", index=False)
    return frame


def _score_embedding(level: dict, embedding: np.ndarray, triplets: np.ndarray, selection_k: int) -> dict:
    recovery = intrinsic_recovery(level["intrinsic"], embedding, triplets, k=15)
    return {
        "intrinsic_triplet_balanced": recovery["intrinsic_triplet_balanced"],
        "intrinsic_triplet_isometric": recovery["intrinsic_triplet_isometric"],
        "arc_triplet_accuracy": recovery["arc_triplet_accuracy"],
        "height_triplet_accuracy": recovery["height_triplet_accuracy"],
        "trust_noisy_k10": trustworthiness(level["X"], embedding, selection_k),
        "trust_clean_k10": trustworthiness(level["clean_train"], embedding, selection_k),
        "trust_noisy_k15": trustworthiness(level["X"], embedding, 15),
        "trust_clean_k15": trustworthiness(level["clean_train"], embedding, 15),
    }


def _fit_views(views: list[np.ndarray], dest: Path, kind: str, weights: np.ndarray | None) -> tuple[np.ndarray, float]:
    cached = dest / "gspace.csv"
    if cached.exists():
        return pd.read_csv(cached, header=None).to_numpy(dtype=float), 0.0
    dest.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    fitted = fit_consensus(views, dest, kind=kind, weights=weights, tau=0.1, percentile=0.5)
    return np.asarray(fitted["embedding"], dtype=float), time.perf_counter() - started


def consensus(config: dict) -> pd.DataFrame:
    """Fit CoMDS only when the prespecified gate says the pool is complementary.

    One method makes method-balanced weights identical to uniform weights, so
    that row reuses the unrestricted fit. Epsilon values with the same
    retained seeds reuse one fit. Latent coordinates score the result and do
    not set the weights.
    """
    root = out_dir(config)
    gate_path = root / "diagnostic_gate.json"
    gate = json.loads(gate_path.read_text())
    if not gate.get("run_consensus"):
        print("consensus not run", flush=True)
        for reason in gate.get("reasons", []):
            print(reason, flush=True)
        return pd.DataFrame()
    r_lib = Path.home() / "R" / "x86_64-pc-linux-gnu-library" / "4.3"
    if r_lib.is_dir():
        import os

        os.environ.setdefault("R_LIBS_USER", str(r_lib))
    open_sigmas = {
        float(row["sigma"])
        for row in gate["by_sigma"]
        if row["split"] and row["complementary"]
    }
    candidates = pd.read_csv(root / "candidates.csv")
    rows = []
    for replication in range(int(config["replications"])):
        triplets = _sample_triplets(
            int(config["n"]),
            int(config["n_triplets"]),
            np.random.default_rng(int(config["triplet_seed0"]) + replication),
        )
        for sigma_index, sigma in enumerate(config["sigmas"]):
            if float(sigma) not in open_sigmas and not any(
                np.isclose(float(sigma), item) for item in open_sigmas
            ):
                continue
            level = _load_level(root, replication, float(sigma))
            pool = candidates[
                (candidates["replication"] == replication) & np.isclose(candidates["sigma"], float(sigma))
            ].sort_values("seed")
            embeddings = [
                np.load(embedding_path(root, replication, float(sigma), int(seed), float(config["lambda"])))
                for seed in pool["seed"]
            ]
            pool = pool.reset_index(drop=True)
            pool["embedding_id"] = pool["seed"].astype(int)
            pool["trust_loss"] = 1.0 - pool["trust_noisy_k10"]
            cell = root / "consensus" / f"rep{replication:02d}_sigma{sigma_tag(sigma)}"
            fitted: dict[tuple, dict] = {}

            def evaluate(rule: str, member_index: np.ndarray, kind: str, weights, epsilon, role: str, note: str):
                key = (kind, tuple(int(i) for i in member_index), None if weights is None else tuple(np.round(weights, 6)))
                if key in fitted and rule not in {"best_observable", "oracle_best"}:
                    previous = fitted[key]
                    rows.append({**previous, "rule": rule, "epsilon": epsilon, "role": role, "note": note, "reused": True})
                    return
                views = [embeddings[int(i)] for i in member_index]
                if len(views) == 1:
                    embedding, seconds = views[0], 0.0
                else:
                    embedding, seconds = _fit_views(views, cell / rule.replace(".", "p"), kind, weights)
                scored = _score_embedding(level, embedding, triplets, int(config["selection_k"]))
                record = {
                    "replication": replication,
                    "sigma": float(sigma),
                    "rule": rule,
                    "epsilon": epsilon,
                    "role": role,
                    "note": note,
                    "n_kept": int(len(member_index)),
                    "seconds": seconds,
                    "reused": False,
                    **scored,
                }
                fitted[key] = record
                rows.append(record)
                print(
                    f"consensus rep {replication} sigma {float(sigma):.2f} {rule} "
                    f"balanced {scored['intrinsic_triplet_balanced']:.3f}",
                    flush=True,
                )

            all_index = np.arange(len(pool))
            best_observable = int(np.lexsort((pool["seed"], -pool["trust_noisy_k10"]))[0])
            oracle = int(np.lexsort((pool["seed"], -pool["intrinsic_triplet_balanced"]))[0])
            evaluate("best_observable", np.array([best_observable]), "none", None, float("nan"), "observable", "max trustworthiness at k=10 on the noisy training data")
            evaluate("oracle_best", np.array([oracle]), "none", None, float("nan"), "oracle", "max balanced triplet; evaluation only")
            evaluate("unrestricted_comds", all_index, "comds", None, float("nan"), "consensus", "uniform")
            evaluate("unrestricted_locomds", all_index, "locomds", None, float("nan"), "consensus", "tau=0.1 percentile=0.5")
            evaluate(
                "method_balanced_comds",
                all_index,
                "comds",
                None,
                float("nan"),
                "consensus",
                "identical to uniform because the pool has one method",
            )
            losses = pool["reference_loss"].to_numpy(dtype=float)
            seen_signatures = {}
            for epsilon in config["epsilons"]:
                keep, _best, _tolerance = membership_mask(losses, float(epsilon))
                signature = tuple(np.flatnonzero(keep).tolist())
                label = "inf" if np.isinf(float(epsilon)) else f"{float(epsilon):g}"
                if signature in seen_signatures:
                    note = f"same retained seeds as {seen_signatures[signature]}"
                else:
                    seen_signatures[signature] = label
                    note = "reference-loss band"
                evaluate(f"rashomon_{label}_comds", np.array(signature), "comds", None, float(epsilon), "consensus", note)
                evaluate(f"rashomon_{label}_locomds", np.array(signature), "locomds", None, float(epsilon), "consensus", note)
            gibbs = gibbs_weights(pool, "reference_loss", beta=float(config["gibbs_beta"]))
            evaluate("full_gibbs", all_index, "comds", gibbs, float("nan"), "consensus", "within-pool softmax of reference loss")
            quality = quality_weights(pool["trust_loss"].to_numpy(dtype=float), beta=float(config["gibbs_beta"]))
            evaluate("quality_weighted", all_index, "comds", quality, float("nan"), "consensus", "softmax of 1 - trustworthiness(k=10)")
            trimmed_pool = trimmed(pool.assign(score=pool["trust_loss"]), float(config["trim_fraction"]))
            evaluate(
                "quality_trim",
                trimmed_pool.index.to_numpy(),
                "comds",
                None,
                float("nan"),
                "consensus",
                "drop the worst quarter by 1 - trustworthiness(k=10)",
            )
            rng = np.random.default_rng(int(config["size_matched_seed0"]) + replication * 10 + sigma_index)
            matched_sizes = sorted({len(signature) for signature in seen_signatures if 1 < len(signature) < len(pool)})
            for size in matched_sizes:
                chosen = np.sort(rng.choice(len(pool), size=size, replace=False))
                evaluate(
                    f"size_matched_{size}",
                    chosen,
                    "comds",
                    None,
                    float("nan"),
                    "baseline",
                    "one random subset matched to a Rashomon size",
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "consensus.csv", index=False)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO / "experiments" / "study14_observation_noise" / "config.yaml",
    )
    parser.add_argument(
        "--stage",
        choices=("prepare", "train", "score", "summarize", "lambda", "consensus", "all"),
        default="all",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    started = time.perf_counter()
    if args.stage in {"prepare", "all"}:
        frame = prepare(config)
        print(f"prepared {len(frame)} dataset rows", flush=True)
    if args.stage in {"train", "all"}:
        trained = train(config, args.workers, args.limit)
        print(f"trained {len(trained)} new embeddings", flush=True)
    if args.limit is not None and args.stage in {"score", "summarize", "all"}:
        print("limit is set, so scoring and the summary are skipped", flush=True)
        return
    if args.stage in {"score", "all"}:
        scored = score(config)
        print(f"scored {len(scored)} embeddings", flush=True)
    if args.stage in {"summarize", "all"}:
        gate = summarize(config)
        print(json.dumps(gate, indent=2), flush=True)
    if args.stage == "consensus":
        consensus(config)
    if args.stage == "lambda":
        trained = train_lambda(config, args.workers)
        print(f"trained {len(trained)} alignment-sweep embeddings", flush=True)
        score_lambda(config)
    print(f"elapsed_seconds {time.perf_counter() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
