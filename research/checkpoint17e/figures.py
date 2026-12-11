"""Figures for Checkpoint 17E. Missing cells stay missing."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from contrasts import AGGREGATORS, primary_metric

EPSILON_ORDER = ["eps_0", "eps_0.005", "eps_0.01", "eps_0.02", "eps_0.05", "eps_0.1", "eps_0.25", "eps_infinity"]
DIFFS = [
    ("restricted_minus_unrestricted", "Restricted minus unrestricted"),
    ("restricted_minus_random", "Restricted minus cardinality-matched random"),
    ("restricted_minus_lowest_native", "Restricted minus lowest-native-loss individual"),
    ("restricted_minus_highest_trust", "Restricted minus highest-trustworthiness individual"),
    ("restricted_minus_members", "Restricted minus mean of its members"),
    ("restricted_minus_sun", "Restricted minus Sun matched-pool refit"),
]


def save(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def diverging(ax, matrix: pd.DataFrame, title: str) -> None:
    values = matrix.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    span = float(np.max(np.abs(finite))) if len(finite) else 1.0
    span = max(span, 1e-6)
    image = ax.imshow(values, cmap="RdYlGn", norm=TwoSlopeNorm(vmin=-span, vcenter=0, vmax=span), aspect="auto")
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(matrix.index)), matrix.index, fontsize=7)
    ax.set_title(title)
    return image


def epsilon_curves(evaluation: pd.DataFrame, directory: Path) -> None:
    frame = evaluation[(evaluation["block"] == "epsilon") & (evaluation["status"] == "scored")]
    frame = frame[frame["method"].isin(AGGREGATORS)]
    metric = "intrinsic_triplet_balanced"
    figure, ax = plt.subplots(figsize=(9, 5))
    for method in AGGREGATORS:
        rows = frame[frame["method"] == method].set_index("condition").reindex(EPSILON_ORDER)
        if metric not in rows.columns:
            continue
        ax.plot(range(len(EPSILON_ORDER)), rows[metric], marker="o", label=method)
    ax.set_xticks(range(len(EPSILON_ORDER)), [item.removeprefix("eps_") for item in EPSILON_ORDER], rotation=45)
    ax.set_xlabel("epsilon")
    ax.set_ylabel("Balanced intrinsic triplet accuracy")
    ax.set_title("Archived pool, exploratory epsilon sweep")
    ax.legend(fontsize=7, ncol=2)
    save(figure, directory / "epsilon_performance.png")


def epsilon_retention(membership: pd.DataFrame, directory: Path) -> None:
    figure, ax = plt.subplots(figsize=(8, 4))
    ordered = membership.set_index("tolerance").reindex(EPSILON_ORDER)
    ax.plot(range(len(EPSILON_ORDER)), ordered["count"], marker="o", label="count")
    ax.set_xticks(range(len(EPSILON_ORDER)), [item.removeprefix("eps_") for item in EPSILON_ORDER], rotation=45)
    ax.set_ylabel("Members retained")
    ax.set_xlabel("epsilon")
    ax.set_title("Archived pool retention")
    twin = ax.twinx()
    twin.plot(range(len(EPSILON_ORDER)), ordered["fraction"], color="tab:orange", marker="s")
    twin.set_ylabel("Fraction")
    save(figure, directory / "epsilon_retention.png")


def performance_heatmap(evaluation: pd.DataFrame, directory: Path) -> None:
    frame = evaluation[(evaluation["block"] == "realization") & (evaluation["status"] == "scored")]
    frame = frame[(frame["method"].isin(AGGREGATORS)) & (frame["condition"] == "rashomon")]
    rows = []
    for record in frame.itertuples():
        metric = primary_metric(record.dataset)
        rows.append({
            "unit": f"{record.dataset} {int(record.data_seed)}",
            "method": record.method,
            "value": getattr(record, metric),
        })
    if not rows:
        return
    matrix = pd.DataFrame(rows).pivot(index="unit", columns="method", values="value")
    matrix = matrix.reindex(columns=[item for item in AGGREGATORS if item in matrix.columns])
    figure, ax = plt.subplots(figsize=(12, 5))
    image = ax.imshow(matrix.to_numpy(dtype=float), aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(matrix.index)), matrix.index, fontsize=7)
    ax.set_title("Restricted aggregation, primary metric")
    figure.colorbar(image, ax=ax, fraction=0.03)
    save(figure, directory / "heatmap_performance.png")


def difference_heatmaps(contrasts: pd.DataFrame, directory: Path) -> None:
    frame = contrasts[contrasts["block"] == "realization"]
    frame = frame[frame["metric"].isin(["intrinsic_triplet_balanced", "within_cluster_trustworthiness"])]
    for column, title in DIFFS:
        rows = []
        for record in frame.itertuples():
            rows.append({
                "unit": f"{record.dataset} {int(record.data_seed)}",
                "method": record.method,
                "value": getattr(record, column),
            })
        if not rows:
            continue
        matrix = pd.DataFrame(rows).pivot(index="unit", columns="method", values="value")
        matrix = matrix.reindex(columns=[item for item in AGGREGATORS if item in matrix.columns])
        figure, ax = plt.subplots(figsize=(12, 5))
        image = diverging(ax, matrix, title)
        figure.colorbar(image, ax=ax, fraction=0.03)
        save(figure, directory / f"heatmap_{column}.png")


def random_distributions(evaluation: pd.DataFrame, directory: Path) -> None:
    frame = evaluation[(evaluation["block"] == "realization") & (evaluation["status"] == "scored")]
    units = frame[["dataset", "data_seed"]].drop_duplicates()
    for record in units.itertuples(index=False):
        metric = primary_metric(record.dataset)
        group = frame[(frame["dataset"] == record.dataset) & (frame["data_seed"] == record.data_seed)]
        figure, ax = plt.subplots(figsize=(8, 6))
        for index, method in enumerate(AGGREGATORS):
            draws = group[(group["method"] == method) & group["condition"].astype(str).str.startswith("random_")]
            values = draws[metric].dropna() if metric in draws else []
            if len(values):
                ax.scatter(values, np.full(len(values), index), color="steelblue", s=18, zorder=2)
            restricted = group[(group["method"] == method) & (group["condition"] == "rashomon")]
            if len(restricted) and metric in restricted and pd.notna(restricted.iloc[0][metric]):
                ax.scatter([restricted.iloc[0][metric]], [index], color="crimson", marker="D", s=28, zorder=3)
        ax.set_yticks(range(len(AGGREGATORS)), AGGREGATORS, fontsize=7)
        ax.set_xlabel(metric)
        ax.set_title(f"{record.dataset} {int(record.data_seed)}: random draws and restricted aggregation")
        save(figure, directory / f"random_{record.dataset}_{int(record.data_seed)}.png")


def paired_points(contrasts: pd.DataFrame, directory: Path) -> None:
    frame = contrasts[contrasts["block"] == "realization"]
    frame = frame[frame["metric"].isin(["intrinsic_triplet_balanced", "within_cluster_trustworthiness"])]
    figure, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=False)
    for ax, (column, title) in zip(axes.ravel(), DIFFS):
        for dataset, group in frame.groupby("dataset"):
            ax.scatter(group["method"], group[column], label=dataset, s=16)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(title, fontsize=8)
        ax.tick_params(axis="x", labelrotation=90, labelsize=6)
    axes[0, 0].legend(fontsize=6)
    save(figure, directory / "paired_differences.png")


def galleries(root: Path, directory: Path) -> None:
    from lib import load_embedding

    for realization in sorted((root / "realizations").glob("*")):
        rashomon = realization / "outputs"
        if not rashomon.exists():
            continue
        paths = []
        for method in AGGREGATORS:
            folder = rashomon / method / "rashomon"
            for name in ("embedding.npy", "embedding.csv", "seed_0.npy", "kpca.csv"):
                path = folder / name
                if path.exists():
                    paths.append((method, path))
                    break
        if not paths:
            continue
        figure, axes = plt.subplots(2, 6, figsize=(12, 4))
        for ax, (method, path) in zip(axes.ravel(), paths):
            embedding = load_embedding(path)
            ax.scatter(embedding[:, 0], embedding[:, 1], s=2, c="black")
            ax.set_title(method, fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
        for ax in axes.ravel()[len(paths):]:
            ax.axis("off")
        save(figure, directory / f"gallery_{realization.name}.png")


def arc_height(evaluation: pd.DataFrame, directory: Path) -> None:
    frame = evaluation[(evaluation["block"] == "realization") & (evaluation["dataset"] != "gaussian")]
    frame = frame[(frame["status"] == "scored") & (frame["condition"] == "rashomon") & frame["method"].isin(AGGREGATORS)]
    if "arc_length_triplet_accuracy" not in frame.columns:
        return
    figure, ax = plt.subplots(figsize=(7, 6))
    for method, group in frame.groupby("method"):
        ax.scatter(group["arc_length_triplet_accuracy"], group["height_triplet_accuracy"], label=method, s=22)
    ax.set_xlabel("Arc-length triplet accuracy")
    ax.set_ylabel("Height triplet accuracy")
    ax.set_title("Restricted aggregators")
    ax.legend(fontsize=6, ncol=2)
    save(figure, directory / "arc_versus_height.png")


def runtime(root: Path, directory: Path) -> None:
    rows = []
    for path in (root / "realizations").glob("*/train_log.jsonl"):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            import json
            record = json.loads(line)
            rows.append({"stage": path.parent.name, "item": "pacmap", "seconds": record.get("seconds", 0)})
    if not rows:
        return
    frame = pd.DataFrame(rows)
    figure, ax = plt.subplots(figsize=(8, 4))
    totals = frame.groupby("stage")["seconds"].sum()
    ax.bar(totals.index, totals.values)
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.set_ylabel("Seconds")
    ax.set_title("PaCMAP candidate generation")
    save(figure, directory / "runtime_training.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--contrasts", type=Path, required=True)
    parser.add_argument("--membership", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evaluation = pd.read_csv(args.evaluation)
    contrasts = pd.read_csv(args.contrasts) if args.contrasts.exists() else pd.DataFrame()
    membership = pd.read_csv(args.membership) if args.membership.exists() else pd.DataFrame()
    if len(membership):
        epsilon_retention(membership, args.out)
    if len(evaluation):
        epsilon_curves(evaluation, args.out)
        performance_heatmap(evaluation, args.out)
        random_distributions(evaluation, args.out)
        arc_height(evaluation, args.out)
    if len(contrasts):
        difference_heatmaps(contrasts, args.out)
        paired_points(contrasts, args.out)
    galleries(args.work, args.out)
    runtime(args.work, args.out)


if __name__ == "__main__":
    main()
