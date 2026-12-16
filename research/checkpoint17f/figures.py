"""Checkpoint 17F figures. Missing tables are skipped rather than drawn as zero."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from common import CP17E, HERE, WORK, log

FIGURES = HERE / "figures"
ARTIFACTS = Path("/opt/cursor/artifacts")
COLORS = {
    "comds": "#0072B2",
    "procrustes_gpa": "#009E73",
    "procrustes_oneshot": "#56B4E9",
    "averaged_distance_mds": "#E69F00",
    "concat_pca": "#D55E00",
    "mean_affinity_spectral": "#CC79A7",
    "metaspec_kpca": "#000000",
    "metaspec_umap": "#F0E442",
    "sun_refit": "#999999",
    "locomds_held_fixed": "#882255",
    "locomds_fixed": "#44AA99",
    "locomds_tuned": "#332288",
    "multisne": "#AA4499",
}


def save(figure: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    figure.savefig(path, dpi=140, bbox_inches="tight")
    shutil.copy2(path, ARTIFACTS / name)
    plt.close(figure)
    log(f"figure {name}")


def loss_vs_quality() -> None:
    table = pd.read_csv(WORK / "unified_results.csv")
    rows = table[(table.source_checkpoint == "17E") & (table.aggregator == "candidate")].copy()
    units = [
        "swiss_s331", "swiss_s44001", "swiss_s44002", "swiss_s44003",
        "scurve_s44001", "scurve_s44002", "scurve_s44003",
    ]
    figure, axes = plt.subplots(2, 4, figsize=(12, 6), sharey=True)
    for axis, unit in zip(axes.ravel(), units):
        part = rows[rows.geometry_unit.eq(unit) & rows.objective.eq("pacmap")]
        axis.scatter(part.native_loss, part.intrinsic_triplet_balanced, c=part.weight, cmap="viridis", s=18)
        axis.set_title(unit.replace("_s", " "), fontsize=9)
        axis.set_xlabel("native loss")
    for objective, axis in (("umap", axes.ravel()[7]),):
        part = rows[rows.objective.eq(objective)]
        axis.scatter(part.native_loss, part.intrinsic_triplet_balanced, s=18, c="#0072B2")
        axis.set_title("UMAP pilot, same Swiss roll", fontsize=9)
    figure.suptitle("Native loss and individual balanced triplet accuracy")
    figure.tight_layout()
    save(figure, "native_loss_vs_quality.png")
    figure, axis = plt.subplots(figsize=(5, 4))
    part = rows[rows.objective.eq("infonce")]
    axis.scatter(part.native_loss, part.intrinsic_triplet_balanced, s=18, c="#D55E00")
    axis.set_xlabel("InfoNCE native loss, temperature 0.5")
    axis.set_ylabel("balanced triplet accuracy")
    axis.set_title("InfoNCE pilot, same Swiss roll")
    save(figure, "native_loss_vs_quality_infonce.png")


def _inclusion_lines(frame: pd.DataFrame, xcolumn: str, path: str, xlabel: str) -> None:
    methods = ["comds", "procrustes_gpa", "procrustes_oneshot", "averaged_distance_mds", "concat_pca", "mean_affinity_spectral", "metaspec_kpca", "metaspec_umap", "sun_refit"]
    pools = list(dict.fromkeys(frame["pool"]))
    figure, axes = plt.subplots(2, 4, figsize=(14, 7), sharey=True)
    for axis, pool in zip(axes.ravel(), pools):
        part = frame[frame.pool.eq(pool)]
        for method in methods:
            rows = part[part.method.eq(method)].sort_values(xcolumn)
            if rows.empty:
                continue
            y = rows.intrinsic_triplet_balanced.to_numpy(dtype=float)
            x = rows[xcolumn].to_numpy(dtype=float)
            finite = np.isfinite(y)
            if method == "sun_refit":
                axis.scatter(x[finite], y[finite], s=16, color=COLORS[method], label=method, zorder=3)
            else:
                axis.plot(x[finite], y[finite], marker="o", ms=3, color=COLORS.get(method, "black"), label=method, lw=1)
        axis.set_title(pool.replace("_", " "), fontsize=8)
        axis.set_xlabel(xlabel, fontsize=8)
    for axis in axes.ravel()[len(pools):]:
        axis.set_axis_off()
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, -0.08))
    figure.suptitle("Exploratory inclusion paths. Sun markers are saved refits only.", fontsize=11)
    figure.tight_layout(rect=(0, 0.06, 1, 0.96))
    save(figure, path)


def inclusion_plots() -> None:
    frame = pd.read_csv(WORK / "inclusion_scores.csv")
    descriptors = pd.read_csv(WORK / "inclusion_descriptors.csv")
    _inclusion_lines(frame, "epsilon_exact", "inclusion_vs_epsilon.png", "exact epsilon")
    _inclusion_lines(frame, "retained_fraction", "inclusion_vs_fraction.png", "retained fraction")
    merged = frame.merge(descriptors[["pool", "step", "mean_individual_balanced", "pairwise_procrustes"]], on=["pool", "step"], how="left")
    _inclusion_lines(merged, "mean_individual_balanced", "inclusion_vs_mean_quality.png", "mean individual balanced triplet")
    _inclusion_lines(merged, "pairwise_procrustes", "inclusion_vs_diversity.png", "pairwise Procrustes disagreement")


def loo_plot() -> None:
    frame = pd.read_csv(WORK / "candidate_contributions.csv")
    methods = ["concat_pca", "averaged_distance_mds", "comds", "locomds_held_fixed"]
    pools = ["scurve_s44001", "scurve_s44002"]
    figure, axes = plt.subplots(2, 4, figsize=(12, 6), sharey=True)
    for row, pool in enumerate(pools):
        for column, method in enumerate(methods):
            axis = axes[row, column]
            part = frame[(frame.pool == pool) & (frame.method == method)]
            if part.empty:
                axis.set_title(f"{pool[-5:]} {method}\nunevaluated", fontsize=8)
                axis.set_axis_off()
                continue
            colors = np.where(part.in_rashomon, "#0072B2", "#D55E00")
            axis.axhline(0, color="0.5", lw=0.8)
            axis.scatter(part.native_rank, part.loo_delta, c=colors, s=16)
            axis.set_title(f"{pool.replace('_', ' ')}\n{method}", fontsize=8)
            if row == 1:
                axis.set_xlabel("native-loss rank")
            if column == 0:
                axis.set_ylabel("leave-one-out delta")
    figure.suptitle("Blue is inside epsilon 0.05. Positive delta means removing the candidate raised the balanced score.")
    figure.tight_layout()
    save(figure, "candidate_contributions.png")


def shared_errors() -> None:
    frame = pd.read_csv(WORK / "shared_errors_candidates.csv")
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for axis, endpoint in zip(axes, ["arc_length", "height", "balanced"]):
        part = frame[frame.endpoint.eq(endpoint)]
        axis.bar(np.arange(len(part)), part.fraction_recovered_by_every_candidate, label="every candidate", color="#009E73")
        axis.bar(np.arange(len(part)), part.fraction_recovered_by_some_candidates, bottom=part.fraction_recovered_by_every_candidate, label="some", color="#E69F00")
        bottom = part.fraction_recovered_by_every_candidate.to_numpy() + part.fraction_recovered_by_some_candidates.to_numpy()
        axis.bar(np.arange(len(part)), part.fraction_recovered_by_no_candidate, bottom=bottom, label="none", color="#D55E00")
        axis.set_xticks(np.arange(len(part)))
        axis.set_xticklabels(part.pool, rotation=90, fontsize=7)
        axis.set_title(endpoint.replace("_", " "))
    axes[0].legend(fontsize=7)
    figure.suptitle("Frozen triplets recovered by the candidate pool")
    figure.tight_layout()
    save(figure, "shared_geometric_errors.png")
    restriction = pd.read_csv(WORK / "shared_errors_restriction.csv")
    comds = restriction[restriction.method.eq("comds")]
    figure, axis = plt.subplots(figsize=(8, 4))
    for endpoint, color in (("arc_length", "#0072B2"), ("height", "#D55E00")):
        part = comds[comds.endpoint.eq(endpoint)]
        axis.plot(part.pool, part.gained_after_restriction / part.n_usable, marker="o", label=f"{endpoint} gained", color=color)
        axis.plot(part.pool, part.lost_after_restriction / part.n_usable, marker="x", label=f"{endpoint} lost", color=color, ls="--")
    axis.tick_params(axis="x", rotation=90, labelsize=7)
    axis.set_ylabel("fraction of usable triplets")
    axis.legend(fontsize=7, ncol=2)
    axis.set_title("CoMDS triplets gained and lost after epsilon-0.05 restriction")
    figure.tight_layout()
    save(figure, "arc_versus_height.png")


def sun_plot() -> None:
    frame = pd.read_csv(WORK / "sun_graphs.csv")

    def family(row: pd.Series) -> str:
        if row.graph in {"unrestricted", "eps_infinity"}:
            return "unrestricted"
        if row.graph in {"rashomon", "eps_0.05"}:
            return "rashomon"
        if str(row.graph).startswith("random"):
            return "random"
        if row.graph in {"cutoff", "ambient_10nn"}:
            return "cutoff" if row.graph == "cutoff" else "ambient"
        return "other"

    frame = frame.copy()
    frame["family_name"] = frame.apply(family, axis=1)
    order = ["ambient", "unrestricted", "rashomon", "cutoff", "random"]
    pools = list(dict.fromkeys(frame["pool"]))
    figure, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    width = 0.15
    for axis, column, title in (
        (axes[0], "latent_precision_arc", "Latent arc-length neighbor precision"),
        (axes[1], "latent_precision_height", "Latent height neighbor precision"),
    ):
        for index, name in enumerate(order):
            values = []
            for pool in pools:
                part = frame[(frame.pool == pool) & (frame.family_name == name)]
                values.append(float(part[column].mean()) if len(part) else np.nan)
            axis.bar(np.arange(len(pools)) + index * width, values, width=width, label=name)
        axis.set_ylabel(title, fontsize=9)
    axes[1].set_xticks(np.arange(len(pools)) + 2 * width)
    axes[1].set_xticklabels(pools, rotation=30, ha="right", fontsize=8)
    axes[0].legend(ncol=5, fontsize=8)
    figure.suptitle("Saved Sun graphs. Random bars are the mean of the cardinality-matched draws.")
    figure.tight_layout()
    save(figure, "sun_graph_quality.png")


def infonce_plot() -> None:
    summary = json.loads((WORK / "infonce_stability.json").read_text())
    draws = pd.read_csv(WORK / "infonce_reference_losses.csv")
    frequency = pd.Series(summary["membership_frequency"]).sort_values()
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].barh(frequency.index, frequency.values, color="#0072B2")
    axes[0].set_xlabel("fraction of reference draws inside epsilon 0.05")
    axes[0].tick_params(axis="y", labelsize=6)
    grouped = draws.groupby("candidate")
    axes[1].scatter(grouped["loss_temperature_0.5"].std(), grouped["in_epsilon_0.05"].mean(), s=18)
    axes[1].set_xlabel("standard deviation of reference loss")
    axes[1].set_ylabel("membership frequency")
    axes[1].set_title(summary["decision"], fontsize=8)
    figure.tight_layout()
    save(figure, "infonce_membership.png")


def hetero_plot() -> None:
    path = WORK / "hetero_scores.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    ok = frame[frame.status.eq("ok")]
    figure, axis = plt.subplots(figsize=(9, 4))
    conditions = list(dict.fromkeys(ok.condition))
    methods = list(dict.fromkeys(ok.method))
    width = 0.12
    for index, method in enumerate(methods):
        part = ok[ok.method.eq(method)].set_index("condition").reindex(conditions)
        axis.bar(np.arange(len(conditions)) + index * width, part.intrinsic_triplet_balanced, width=width, label=method, color=COLORS.get(method, f"C{index}"))
    axis.set_xticks(np.arange(len(conditions)) + width * 2)
    axis.set_xticklabels(conditions, rotation=30, ha="right", fontsize=8)
    axis.set_ylabel("balanced triplet accuracy")
    axis.set_ylim(0.60, 0.82)
    axis.legend(fontsize=7, ncol=3)
    axis.set_title("Exploratory heterogeneous pool on Swiss roll seed 44001")
    figure.tight_layout()
    save(figure, "heterogeneous_pool.png")


def evidence_plot() -> None:
    table = pd.read_csv(CP17E / "evaluation.csv")
    methods = ["comds", "locomds_fixed", "sun_refit", "metaspec_umap", "concat_pca", "averaged_distance_mds", "procrustes_gpa", "multisne"]
    units = [(dataset, seed) for dataset in ("swiss", "scurve", "gaussian") for seed in (44001, 44002, 44003)]
    matrix = np.full((len(methods), len(units)), np.nan)
    for column, (dataset, seed) in enumerate(units):
        block = table[(table.block == "realization") & (table.dataset == dataset) & (table.data_seed == seed)]
        metric = "within_cluster_trustworthiness" if dataset == "gaussian" else "intrinsic_triplet_balanced"
        for row, method in enumerate(methods):
            full = block[(block.method == method) & (block.condition == "unrestricted")]
            restricted = block[(block.method == method) & (block.condition == "rashomon")]
            if full.empty or restricted.empty:
                continue
            matrix[row, column] = float(restricted.iloc[0][metric] - full.iloc[0][metric])
    figure, axis = plt.subplots(figsize=(10, 4.5))
    masked = np.ma.masked_invalid(matrix)
    image = axis.imshow(masked, cmap="RdYlGn", norm=TwoSlopeNorm(vmin=-0.1, vcenter=0, vmax=0.1), aspect="auto")
    image.cmap.set_bad("0.85")
    axis.set_xticks(range(len(units)))
    axis.set_xticklabels([f"{dataset[:2]}{seed % 10}" for dataset, seed in units], fontsize=8)
    axis.set_yticks(range(len(methods)))
    axis.set_yticklabels(methods, fontsize=8)
    axis.set_title("Restricted minus unrestricted on the nine independent realizations")
    figure.colorbar(image, ax=axis, fraction=0.03, pad=0.02)
    figure.tight_layout()
    save(figure, "evidence_summary.png")


def main() -> None:
    steps = [
        ("unified_results.csv", loss_vs_quality),
        ("inclusion_scores.csv", inclusion_plots),
        ("candidate_contributions.csv", loo_plot),
        ("shared_errors_candidates.csv", shared_errors),
        ("sun_graphs.csv", sun_plot),
        ("infonce_stability.json", infonce_plot),
        ("hetero_scores.csv", hetero_plot),
        ("unified_results.csv", evidence_plot),
    ]
    for name, function in steps:
        if not (WORK / name).exists():
            log(f"skip figure, missing {name}")
            continue
        function()


if __name__ == "__main__":
    main()
