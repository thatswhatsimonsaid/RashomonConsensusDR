"""Heatmap of the LoCoMDS selection score, one cell of the 81-cell grid."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path("/agent/repos/RashomonConsensusDR/research/checkpoint17c")


def main() -> None:
    scores = pd.read_csv(HERE / "work" / "consensus" / "locomds_selection_scores.csv")
    ties = pd.read_csv(HERE / "work" / "consensus" / "locomds_ties.csv")
    cells = pd.read_csv(HERE / "work" / "consensus" / "locomds_cells.csv")
    table = scores.pivot(index="tau", columns="percentile", values="max_adjusted_lcmc")
    table = table.sort_index(ascending=False)
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    image = ax.imshow(table.to_numpy(), cmap="magma", aspect="auto")
    ax.set_xticks(range(table.shape[1]), [f"{value:g}" for value in table.columns])
    ax.set_yticks(range(table.shape[0]), [f"{value:g}" for value in table.index])
    ax.set_xlabel("percentile")
    ax.set_ylabel("tau")
    ax.set_title("LoCoMDS max adjusted LCMC below k'")
    for tau, percentile, marker in ((10, 0.4, "*"), (0.1, 0.5, "o")):
        row = list(table.index).index(tau)
        col = list(table.columns).index(percentile)
        ax.scatter([col], [row], marker=marker, s=80, c="white", linewidths=0.6, edgecolors="black")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(HERE / "locomds_heatmap.png", dpi=140)
    plt.close(fig)
    print("ties", len(ties))
    print(scores.head(8).to_string(index=False))
    print("selected file first cell row is not the selection; see ties and the tuned embedding log")


if __name__ == "__main__":
    main()
