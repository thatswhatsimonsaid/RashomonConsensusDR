"""Distance-average decomposition on the stored Checkpoint 11 UMAP restarts.

The average is the mean of RMS-normalized upper-triangular distances. It is
not a CoMDS fit. Latent coordinates are the evaluation target only. They are
not used to choose embeddings or epsilon.

The script records, for each replication and noise level:

- ensemble squared error, mean member squared error, ambiguity, best-member
  squared error, and the trustworthiness-selected member's squared error
- the ratio of ensemble error to best-member error
- the ambiguity as a fraction of mean member error

An independent unbiased model with equal variances would put the ensemble
error at the best-member error divided by the number of embeddings. A shared
distortion leaves the ensemble error near the best-member error. No threshold
in this script launches another fit.

    PYTHONPATH=redr python redr/scripts/analyze_distance_ambiguity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "redr"))

from redr.consensus_theory import ambiguity_decomposition  # noqa: E402
from redr.intrinsic import balance_axes  # noqa: E402
from redr.rashomon import membership_mask  # noqa: E402
from sklearn.metrics import pairwise_distances  # noqa: E402


ROOT = REPO / "results" / "checkpoint11" / "observation_noise"
OUT = REPO / "results" / "checkpoint13" / "distance_ambiguity"


def _normalized_upper(coordinates: np.ndarray) -> np.ndarray:
    centered = np.asarray(coordinates, dtype=float)
    centered = centered - centered.mean(axis=0)
    distances = pairwise_distances(centered)
    iu = np.triu_indices(centered.shape[0], k=1)
    values = distances[iu]
    scale = np.sqrt(np.mean(values**2))
    return values / scale


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    candidates = pd.read_csv(ROOT / "candidates.csv")
    rows = []
    for replication in range(5):
        pack = np.load(ROOT / "datasets" / f"rep{replication:02d}.npz")
        target = _normalized_upper(balance_axes(pack["intrinsic"]))
        for sigma in (0.0, 0.05, 0.10, 0.20, 0.40):
            pool = candidates[
                (candidates["replication"] == replication) & np.isclose(candidates["sigma"], sigma)
            ].sort_values("seed")
            keep, _best, _tolerance = membership_mask(pool["reference_loss"].to_numpy(dtype=float), 0.05)
            retained = pool.iloc[np.flatnonzero(keep)]
            vectors = []
            for seed in retained["seed"].to_numpy(dtype=int):
                path = (
                    ROOT
                    / "embeddings"
                    / f"rep{replication:02d}_sigma{sigma:.2f}_lam0.000_seed{seed:02d}.npy"
                )
                vectors.append(_normalized_upper(np.load(path)))
            members = np.vstack(vectors)
            parts = ambiguity_decomposition(members, target)
            trust_pos = int(np.argmax(retained["trust_noisy_k10"].to_numpy(dtype=float)))
            trust_error = float(np.sum((members[trust_pos] - target) ** 2))
            record = {
                "replication": replication,
                "sigma": float(sigma),
                "n_retained": int(len(retained)),
                "ensemble_error": parts["ensemble_error"],
                "mean_member_error": parts["mean_member_error"],
                "ambiguity": parts["ambiguity"],
                "best_error": parts["best_error"],
                "trust_selected_error": trust_error,
                "ensemble_over_best": parts["ensemble_error"] / parts["best_error"],
                "ambiguity_fraction": parts["ambiguity"] / parts["mean_member_error"],
                "independent_benchmark": parts["best_error"] / len(retained),
            }
            rows.append(record)
            print(
                f"rep {replication} sigma {sigma:.2f} "
                f"ensemble/best {record['ensemble_over_best']:.3f} "
                f"ambiguity {record['ambiguity_fraction']:.3f}",
                flush=True,
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "distance_ambiguity.csv", index=False)
    means = frame.groupby("sigma")[
        ["ensemble_over_best", "ambiguity_fraction", "ensemble_error", "best_error", "trust_selected_error"]
    ].mean()
    means.to_csv(OUT / "distance_ambiguity_means.csv")

    figure = OUT / "figures"
    figure.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.plot(means.index, means["ensemble_over_best"], marker="o", label="ensemble error / best member")
    ax.plot(means.index, means["ambiguity_fraction"], marker="o", label="ambiguity / mean member error")
    ax.axhline(1.0, color="0.5", linewidth=0.8)
    ax.set_xlabel("sigma")
    ax.set_ylabel("ratio")
    ax.set_ylim(0.0, 1.45)
    ax.set_title("Distance averaging on stored UMAP restarts")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure / "distance_ambiguity.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
