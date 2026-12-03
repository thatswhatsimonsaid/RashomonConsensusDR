"""Does kNN agreement across stored UMAP restarts recover latent neighbors?

Reads Checkpoint 11 embeddings. Does not train, and does not fit CoMDS.
A CoMDS comparison is not launched from this script. The decision rule is
recorded in the output so the threshold is the one fixed here, before the
table is interpreted.

    PYTHONPATH=redr python redr/scripts/analyze_graph_support.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "redr"))

from redr.graph_support import directed_support, edge_rates, truth_mask  # noqa: E402
from redr.intrinsic import balance_axes  # noqa: E402
from redr.metrics import knn_indices  # noqa: E402
from redr.rashomon import membership_mask  # noqa: E402


ROOT = REPO / "results" / "checkpoint11" / "observation_noise"
OUT = REPO / "results" / "checkpoint12" / "graph_support"
K = 15
# Fixed before reading the support table. CoMDS is not fit from this rule
# inside the script; the report uses the flag as the stopping decision.
PRECISION_MARGIN = 0.05
SUPPORT_THRESHOLD = 0.8
OBSERVATION_OVERLAP_CAP = 0.9


def _level(replication: int, sigma: float) -> dict:
    pack = np.load(ROOT / "datasets" / f"rep{replication:02d}.npz")
    tag = f"{float(sigma):.2f}"
    return {
        "X": pack[f"X_{tag}"],
        "intrinsic": balance_axes(pack["intrinsic"]),
        "clean": pack["clean_train"],
    }


def _embeddings(replication: int, sigma: float, seeds: list[int]) -> list[np.ndarray]:
    tag = f"{float(sigma):.2f}"
    return [
        np.load(ROOT / "embeddings" / f"rep{replication:02d}_sigma{tag}_lam0.000_seed{seed:02d}.npy")
        for seed in seeds
    ]


def _precision(index: np.ndarray, truth: np.ndarray) -> float:
    mask = truth_mask(index, truth.shape[0])
    hits = int((mask & truth).sum())
    return float(hits / mask.sum()) if mask.sum() else float("nan")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    candidates = pd.read_csv(ROOT / "candidates.csv")
    rows = []
    for replication in range(5):
        for sigma in (0.0, 0.05, 0.10, 0.20, 0.40):
            pool = candidates[
                (candidates["replication"] == replication) & np.isclose(candidates["sigma"], sigma)
            ].sort_values("seed")
            losses = pool["reference_loss"].to_numpy(dtype=float)
            keep, _best, _tol = membership_mask(losses, 0.05)
            seeds = pool["seed"].to_numpy(dtype=int)
            retained = seeds[keep]
            level = _level(replication, sigma)
            truth = truth_mask(knn_indices(level["intrinsic"], K), level["intrinsic"].shape[0])
            noisy = knn_indices(level["X"], K)
            clean = knn_indices(level["clean"], K)
            embeddings = _embeddings(replication, sigma, list(retained))
            support = directed_support(embeddings, K)
            best_pos = int(np.lexsort((pool["seed"].to_numpy(), -pool["trust_noisy_k10"].to_numpy()))[0])
            best_seed = int(pool.iloc[best_pos]["seed"])
            best = np.load(
                ROOT / "embeddings" / f"rep{replication:02d}_sigma{sigma:.2f}_lam0.000_seed{best_seed:02d}.npy"
            )
            record = {
                "replication": replication,
                "sigma": float(sigma),
                "n_retained": int(len(retained)),
                "observation_precision": _precision(noisy, truth),
                "clean_precision": _precision(clean, truth),
                "best_precision": _precision(knn_indices(best, K), truth),
            }
            for threshold in (0.5, 0.8, 1.0):
                rates = edge_rates(support, truth, threshold)
                record[f"precision_{threshold}"] = rates["precision"]
                record[f"recall_{threshold}"] = rates["recall"]
                record[f"n_selected_{threshold}"] = rates["n_selected"]
                selected = support >= threshold
                np.fill_diagonal(selected, False)
                noisy_mask = truth_mask(noisy, support.shape[0])
                overlap = float((selected & noisy_mask).sum() / selected.sum()) if selected.sum() else float("nan")
                record[f"observation_overlap_{threshold}"] = overlap
            rows.append(record)
            print(
                f"rep {replication} sigma {sigma:.2f} "
                f"support0.8 {record['precision_0.8']:.3f} "
                f"obs {record['observation_precision']:.3f} "
                f"best {record['best_precision']:.3f}",
                flush=True,
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "support_precision.csv", index=False)
    means = frame.groupby("sigma")[
        [
            "observation_precision",
            "clean_precision",
            "best_precision",
            "precision_0.5",
            "precision_0.8",
            "precision_1.0",
            "recall_0.5",
            "recall_0.8",
            "recall_1.0",
            "observation_overlap_0.8",
        ]
    ].mean()
    zero = means.loc[0.0]
    beats_observation = float(zero["precision_0.8"] - zero["observation_precision"]) >= PRECISION_MARGIN
    beats_best = float(zero["precision_0.8"] - zero["best_precision"]) >= PRECISION_MARGIN
    not_just_observation = float(zero["observation_overlap_0.8"]) < OBSERVATION_OVERLAP_CAP
    decision = {
        "support_threshold": SUPPORT_THRESHOLD,
        "precision_margin": PRECISION_MARGIN,
        "observation_overlap_cap": OBSERVATION_OVERLAP_CAP,
        "sigma0_precision_0.8": float(zero["precision_0.8"]),
        "sigma0_observation_precision": float(zero["observation_precision"]),
        "sigma0_best_precision": float(zero["best_precision"]),
        "sigma0_observation_overlap_0.8": float(zero["observation_overlap_0.8"]),
        "run_comds": bool(beats_observation and beats_best and not_just_observation),
    }
    (OUT / "decision.json").write_text(json.dumps(decision, indent=2))
    print(json.dumps(decision, indent=2), flush=True)

    figure = OUT / "figures"
    figure.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.plot(means.index, means["precision_0.8"], marker="o", label="support ≥ 0.8")
    ax.plot(means.index, means["best_precision"], marker="o", label="best embedding by trustworthiness")
    ax.plot(means.index, means["observation_precision"], marker="o", label="noisy observation 15-NN")
    ax.plot(means.index, means["clean_precision"], marker="o", label="clean observation 15-NN")
    ax.set_xlabel("sigma")
    ax.set_ylabel("precision against latent 15-NN")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Agreement is not latent accuracy")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure / "support_precision.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
