"""Galleries and heatmaps for the archived-pool comparison."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

HERE = Path("/agent/repos/RashomonConsensusDR/research/checkpoint17d")
POOL = Path("/agent/repos/RashomonConsensusDR/research/checkpoint17c/work")
METHODS = [
    "sun_refit", "comds", "locomds_tuned", "locomds_fixed", "locomds_pilot_cell",
    "procrustes_gpa", "procrustes_oneshot", "distance_mds", "spectral",
    "metaspec_kpca", "metaspec_umap", "multisne", "concat_pca",
]
CONDITIONS = ["unrestricted", "rashomon", "cutoff", "random_mean"]


def load_embedding(method: str, condition: str) -> np.ndarray | None:
    directory = HERE / "work" / "outputs" / method / condition
    if method == "sun_refit":
        path = directory / "seed_0.npy"
        return np.load(path) if path.exists() else None
    if method == "metaspec_kpca":
        path = HERE / "work" / "outputs" / "metaspec" / condition / "kpca.csv"
        return np.loadtxt(path, delimiter=",") if path.exists() else None
    if method == "metaspec_umap":
        path = HERE / "work" / "outputs" / "metaspec" / condition / "umap.csv"
        return np.loadtxt(path, delimiter=",") if path.exists() else None
    npy = directory / "embedding.npy"
    csv = directory / "embedding.csv"
    if npy.exists():
        return np.load(npy)
    if csv.exists():
        return np.loadtxt(csv, delimiter=",")
    return None


def panel(ax, embedding, color, title: str) -> None:
    if embedding is None:
        ax.set_title(title + " (missing)", fontsize=8)
        ax.axis("off")
        return
    ax.scatter(embedding[:, 0], embedding[:, 1], c=color, s=8, cmap="viridis", linewidths=0)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def gallery(condition: str, filename: str) -> None:
    color = np.loadtxt(POOL / "latent_t_height.csv", delimiter=",")[:, 0]
    latent = np.loadtxt(POOL / "latent_t_height.csv", delimiter=",")
    names = [("latent (t, height)", latent)]
    for method in METHODS:
        names.append((method, load_embedding(method, condition)))
    columns = 5
    rows = int(np.ceil(len(names) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(2.8 * columns, 2.7 * rows))
    flat = np.atleast_1d(axes).ravel()
    for ax, (title, embedding) in zip(flat, names):
        panel(ax, embedding, color, title)
    for ax in flat[len(names):]:
        ax.axis("off")
    fig.suptitle(f"Embeddings from the {condition} pool", fontsize=11)
    fig.tight_layout()
    fig.savefig(HERE / filename, dpi=140)
    plt.close(fig)


def matrix(frame: pd.DataFrame) -> pd.DataFrame:
    values = []
    for method in METHODS:
        row = []
        for condition in CONDITIONS:
            if condition == "random_mean":
                block = frame[(frame["method"] == method) & frame["condition"].str.startswith("random_") & (frame["status"] == "ok")]
            else:
                block = frame[(frame["method"] == method) & (frame["condition"] == condition) & (frame["status"] == "ok")]
            row.append(float(block["intrinsic_triplet_balanced"].mean()) if len(block) else np.nan)
        values.append(row)
    return pd.DataFrame(values, index=METHODS, columns=CONDITIONS)


def cell_status(frame: pd.DataFrame, method: str, condition: str) -> str:
    if condition == "random_mean":
        block = frame[(frame["method"] == method) & frame["condition"].str.startswith("random_")]
    else:
        block = frame[(frame["method"] == method) & (frame["condition"] == condition)]
    if block.empty:
        return "unevaluated"
    statuses = set(block["status"])
    if statuses == {"ok"}:
        return "ok"
    if "failed" in statuses and "ok" not in statuses:
        return "failed"
    if "failed" in statuses:
        return "partial"
    if statuses == {"missing"}:
        return "missing"
    return "partial"


def heatmaps(frame: pd.DataFrame) -> None:
    scores = matrix(frame)
    scores.to_csv(HERE / "work" / "score_matrix.csv")
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    image = ax.imshow(scores.to_numpy(), cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(CONDITIONS)), CONDITIONS, rotation=30, ha="right")
    ax.set_yticks(range(len(METHODS)), METHODS)
    for row, method in enumerate(METHODS):
        for col, condition in enumerate(CONDITIONS):
            value = scores.iloc[row, col]
            status = cell_status(frame, method, condition)
            if status == "failed":
                label = "fail"
            elif status in ("missing", "unevaluated"):
                label = "n/a"
            elif np.isnan(value):
                label = "n/a"
            else:
                label = f"{value:.3f}"
                if condition == "random_mean":
                    n_draws = int(((frame["method"] == method) & frame["condition"].str.startswith("random_") & (frame["status"] == "ok")).sum())
                    label = f"{value:.3f}\nn={n_draws}"
            ax.text(col, row, label, ha="center", va="center", color="white", fontsize=7)
    ax.set_title("Balanced intrinsic triplet accuracy")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(HERE / "heatmap_scores.png", dpi=140)
    plt.close(fig)

    reference = float(frame.loc[frame["method"] == "lowest_native_loss", "intrinsic_triplet_balanced"].iloc[0])
    delta = scores - reference
    finite = np.abs(delta.to_numpy()[np.isfinite(delta.to_numpy())])
    limit = float(finite.max()) if len(finite) else 0.1
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    image = ax.imshow(delta.to_numpy(), cmap="RdYlGn", norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit), aspect="auto")
    ax.set_xticks(range(len(CONDITIONS)), CONDITIONS, rotation=30, ha="right")
    ax.set_yticks(range(len(METHODS)), METHODS)
    for row, method in enumerate(METHODS):
        for col, condition in enumerate(CONDITIONS):
            value = delta.iloc[row, col]
            status = cell_status(frame, method, condition)
            if status == "failed":
                label = "fail"
            elif np.isnan(value):
                label = "n/a"
            else:
                label = f"{value:+.3f}"
            ax.text(col, row, label, ha="center", va="center", fontsize=7)
    ax.set_title("Difference from the lowest-native-loss individual")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(HERE / "heatmap_versus_best.png", dpi=140)
    plt.close(fig)


def paired(frame: pd.DataFrame) -> None:
    rows = []
    for method in METHODS:
        left = frame[(frame["method"] == method) & (frame["condition"] == "rashomon") & (frame["status"] == "ok")]
        right = frame[(frame["method"] == method) & (frame["condition"] == "unrestricted") & (frame["status"] == "ok")]
        if left.empty or right.empty:
            continue
        rows.append((method, float(left["intrinsic_triplet_balanced"].iloc[0] - right["intrinsic_triplet_balanced"].iloc[0])))
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    if rows:
        names, diffs = zip(*rows)
        colors = ["#1a9850" if value > 0 else "#d73027" for value in diffs]
        ax.barh(names, diffs, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Rashomon subset minus all 24 candidates")
    ax.set_title("Restricted versus unrestricted")
    fig.tight_layout()
    fig.savefig(HERE / "paired_restriction.png", dpi=140)
    plt.close(fig)


def random_distributions(frame: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    positions = []
    for index, method in enumerate(METHODS):
        draws = frame[(frame["method"] == method) & frame["condition"].str.startswith("random_") & (frame["status"] == "ok")]
        rashomon = frame[(frame["method"] == method) & (frame["condition"] == "rashomon") & (frame["status"] == "ok")]
        members = frame[(frame["method"] == "mean_subset_members") & frame["condition"].str.startswith("random_") & (frame["status"] == "ok")]
        if len(members):
            ax.scatter(np.full(len(members), index) - 0.12, members["intrinsic_triplet_balanced"], color="#9e9ac8", s=16, marker="x", zorder=2)
        if len(draws):
            ax.scatter(np.full(len(draws), index), draws["intrinsic_triplet_balanced"], color="#4c78a8", s=18, zorder=3)
        if len(rashomon):
            ax.scatter([index], rashomon["intrinsic_triplet_balanced"], color="#e45756", marker="D", s=36, zorder=4)
        positions.append(index)
    ax.scatter([], [], color="#4c78a8", s=18, label="aggregated draw")
    ax.scatter([], [], color="#9e9ac8", s=16, marker="x", label="mean individual in that draw")
    ax.scatter([], [], color="#e45756", marker="D", s=36, label="Rashomon aggregation")
    ax.legend(frameon=False, fontsize=8)
    ax.set_xticks(positions, METHODS, rotation=40, ha="right")
    ax.set_ylabel("balanced intrinsic triplet")
    ax.set_title("Random six-candidate draws and the Rashomon subset")
    fig.tight_layout()
    fig.savefig(HERE / "random_distributions.png", dpi=140)
    plt.close(fig)


def runtime() -> None:
    rows = []
    outputs = HERE / "work" / "outputs"
    seen = set()
    for record in outputs.glob("*/*/record.txt"):
        text = record.read_text()
        seconds = None
        for line in text.splitlines():
            if line.startswith("seconds "):
                seconds = float(line.split()[1])
        if seconds is not None:
            key = (record.parents[1].name, record.parent.name)
            seen.add(key)
            rows.append({"method": key[0], "subset": key[1], "seconds": seconds})
    for record in outputs.glob("*/*/record.json"):
        key = (record.parents[1].name, record.parent.name)
        if key in seen:
            continue
        payload = json.loads(record.read_text())
        if payload.get("runtime_included") is False:
            continue
        value = payload.get("seconds")
        if isinstance(value, dict):
            value = sum(float(item) for item in value.values())
        try:
            rows.append({"method": key[0], "subset": key[1], "seconds": float(value)})
        except (TypeError, ValueError):
            continue
    frame = pd.DataFrame(rows)
    if frame.empty:
        return
    totals = frame.groupby("method")["seconds"].sum().sort_values()
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.barh(totals.index, totals.values, color="#4c78a8")
    ax.set_xlabel("sum of recorded seconds")
    ax.set_title("Runtime by aggregator")
    fig.tight_layout()
    fig.savefig(HERE / "runtime.png", dpi=140)
    plt.close(fig)
    totals.to_csv(HERE / "work" / "runtime_totals.csv")


def arc_height(frame: pd.DataFrame) -> None:
    block = frame[(frame["condition"].isin(["rashomon", "unrestricted"])) & (frame["status"] == "ok") & frame["method"].isin(METHODS)]
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    colors = plt.cm.tab20(np.linspace(0, 1, len(METHODS)))
    for color, method in zip(colors, METHODS):
        part = block[block["method"] == method]
        rashomon = part[part["condition"] == "rashomon"]
        unrestricted = part[part["condition"] == "unrestricted"]
        if len(unrestricted):
            ax.scatter(unrestricted["arc_triplet_accuracy"], unrestricted["height_triplet_accuracy"], marker="s", s=36, color=color, label=method)
        if len(rashomon):
            ax.scatter(rashomon["arc_triplet_accuracy"], rashomon["height_triplet_accuracy"], marker="o", s=36, color=color)
    ax.scatter([], [], marker="o", c="black", s=36, label="rashomon")
    ax.scatter([], [], marker="s", c="black", s=36, label="unrestricted")
    ax.set_xlabel("arc triplet accuracy")
    ax.set_ylabel("height triplet accuracy")
    ax.set_title("Parameter-balanced arc recovery and height recovery")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(HERE / "arc_versus_height.png", dpi=140)
    plt.close(fig)


def locomds_diagnostics() -> None:
    root = HERE / "work" / "outputs" / "locomds_tuned"
    rows = []
    panels = []
    for directory in sorted(path for path in root.iterdir() if path.is_dir()):
        scores_path = directory / "selection_scores.csv"
        cells_path = directory / "cells.csv"
        if not scores_path.exists():
            continue
        item = {"subset": directory.name}
        record_txt = directory / "record.txt"
        record_json = directory / "record.json"
        if record_txt.exists():
            for line in record_txt.read_text().splitlines():
                parts = line.split(maxsplit=1)
                if len(parts) == 2:
                    item[parts[0]] = parts[1]
        elif record_json.exists():
            payload = json.loads(record_json.read_text())
            item["seconds"] = payload.get("seconds")
            item["note"] = payload.get("note", "")
        table = pd.read_csv(scores_path)
        top = float(table["max_adjusted_lcmc"].iloc[0])
        item["cells_within_0.005"] = int((table["max_adjusted_lcmc"] >= top - 0.005).sum())
        item["top_score"] = top
        if cells_path.exists():
            cells = pd.read_csv(cells_path)
            item["cells_at_cap"] = int((cells["niter"] >= 300).sum())
            item["n_cells"] = int(len(cells))
        panels.append((directory.name, table))
        rows.append(item)
    if rows:
        pd.DataFrame(rows).to_csv(HERE / "work" / "locomds_diagnostics.csv", index=False)
    if not panels:
        return
    columns = min(3, len(panels))
    nrows = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(nrows, columns, figsize=(4.2 * columns, 3.6 * nrows), squeeze=False)
    flat = axes.ravel()
    for ax, (name, table) in zip(flat, panels):
        grid = table.pivot(index="tau", columns="percentile", values="max_adjusted_lcmc").sort_index(ascending=False)
        image = ax.imshow(grid.to_numpy(), cmap="magma", aspect="auto")
        ax.set_xticks(range(grid.shape[1]), [f"{value:g}" for value in grid.columns], fontsize=7)
        ax.set_yticks(range(grid.shape[0]), [f"{value:g}" for value in grid.index], fontsize=7)
        top = float(table["max_adjusted_lcmc"].max())
        winners = table[table["max_adjusted_lcmc"] >= top - 1e-12]
        for _, winner in winners.iterrows():
            row = list(grid.index).index(winner["tau"])
            col = list(grid.columns).index(winner["percentile"])
            ax.scatter([col], [row], marker="*", s=70, c="white", linewidths=0.4, edgecolors="black")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("percentile")
        ax.set_ylabel("tau")
        fig.colorbar(image, ax=ax, fraction=0.046)
    for ax in flat[len(panels):]:
        ax.axis("off")
    fig.suptitle("LoCoMDS adjusted-LCMC selection score", fontsize=12)
    fig.tight_layout()
    fig.savefig(HERE / "locomds_selection.png", dpi=140)
    plt.close(fig)


def main() -> None:
    frame = pd.read_csv(HERE / "work" / "evaluation.csv")
    gallery("rashomon", "gallery_rashomon.png")
    gallery("unrestricted", "gallery_unrestricted.png")
    heatmaps(frame)
    paired(frame)
    random_distributions(frame)
    runtime()
    arc_height(frame)
    locomds_diagnostics()
    print("figures written")


if __name__ == "__main__":
    main()
