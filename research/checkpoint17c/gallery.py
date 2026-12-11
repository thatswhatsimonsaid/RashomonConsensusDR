"""Embedding gallery. Point color is latent t. Every panel has equal aspect."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path("/agent/repos/RashomonConsensusDR/research/checkpoint17c")


def panel(ax, embedding, color, title: str) -> None:
    ax.scatter(embedding[:, 0], embedding[:, 1], c=color, s=8, cmap="viridis", linewidths=0)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    work = HERE / "work"
    latent = np.loadtxt(work / "latent_t_height.csv", delimiter=",")
    observed = np.loadtxt(work / "observed_xyz.csv", delimiter=",")
    color = latent[:, 0]
    losses = pd.read_csv(work / "candidate_losses.csv")
    evaluation = pd.read_csv(work / "evaluation.csv")
    directory = work / "embeddings" / "swiss400" / "pacmap" / "pca"

    weights = sorted(losses["weight"].unique())
    seeds = sorted(losses["seed"].unique())
    fig, axes = plt.subplots(len(seeds) + 1, len(weights), figsize=(2.1 * len(weights), 2.15 * (len(seeds) + 1)))
    panel(axes[0, 0], latent, color, "latent unfolding")
    panel(axes[0, 1], observed[:, :2], color, "observed roll")
    for extra in range(2, len(weights)):
        axes[0, extra].axis("off")
    for row, seed in enumerate(seeds):
        for col, weight in enumerate(weights):
            match = losses[(losses["seed"] == seed) & (np.isclose(losses["weight"], weight))].iloc[0]
            panel(axes[row + 1, col], np.load(directory / match.file), color, f"λ={weight:g} seed {seed}")
    fig.tight_layout()
    fig.savefig(HERE / "candidate_gallery.png", dpi=140)
    plt.close(fig)

    named = []
    named.append(("latent unfolding", latent))
    named.append(("observed roll", observed[:, :2]))
    zero = losses[(losses["weight"] == 0) & (losses["seed"] == 0)].iloc[0]
    named.append(("unaligned seed 0", np.load(directory / zero.file)))
    lowest = losses.loc[losses["native"].idxmin()]
    named.append((f"lowest native λ={lowest.weight:g} s{int(lowest.seed)}", np.load(directory / lowest.file)))
    trust_name = evaluation.loc[evaluation.loc[evaluation["group"] == "candidate", "ambient_trustworthiness"].idxmax(), "name"]
    trust_row = evaluation[evaluation["name"] == trust_name].iloc[0]
    trust_file = losses[(np.isclose(losses["weight"], trust_row.weight)) & (losses["seed"] == trust_row.seed)].iloc[0].file
    named.append(("highest ambient trust", np.load(directory / trust_file)))
    for arm, title in (("cutoff", "Sun cutoff refit s0"), ("matched", "matched-pool refit s0"), ("ambient", "ambient-graph refit s0")):
        path = work / "refits" / arm / "seed_0.npy"
        if path.exists():
            named.append((title, np.load(path)))
    for filename, title in (
        ("comds.csv", "CoMDS"),
        ("locomds_tuned.csv", "tuned LoCoMDS"),
        ("locomds_fixed.csv", "fixed LoCoMDS τ=0.1 p=0.5"),
        ("locomds_adapted.csv", "LoCoMDS distinct-point walk"),
    ):
        path = work / "consensus" / filename
        if path.exists():
            named.append((title, np.loadtxt(path, delimiter=",")))
    oracle = evaluation[evaluation["oracle"]].iloc[0]
    oracle_file = losses[(np.isclose(losses["weight"], oracle.weight)) & (losses["seed"] == int(oracle.seed))].iloc[0].file
    named.append(("oracle individual", np.load(directory / oracle_file)))

    columns = 4
    rows = int(np.ceil(len(named) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3.1 * columns, 3.0 * rows))
    flat = np.atleast_1d(axes).ravel()
    for ax, (title, embedding) in zip(flat, named):
        panel(ax, embedding, color, title)
    for ax in flat[len(named):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(HERE / "comparison_gallery.png", dpi=140)
    plt.close(fig)
    print("gallery", len(named))


if __name__ == "__main__":
    main()
