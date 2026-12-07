"""Figures for the REDR diversity visual summary.

Reads committed tables and the Checkpoint 2 S-curve coordinates. It does not
train a dimension-reduction model. Neighborhood overlap in Panel A is the
Checkpoint 9 pointwise 15-neighborhood Jaccard. Panel C uses the Checkpoint 11
tables: Procrustes RMSE after centering, RMS scaling, and orthogonal
Procrustes, and neighborhood disagreement equal to one minus the graph Jaccard
of symmetrized 15-nearest-neighbor graphs. Those two overlap definitions are
not interchangeable.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.linalg import orthogonal_procrustes
from sklearn.datasets import make_s_curve
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "redr") not in sys.path:
    sys.path.insert(0, str(ROOT / "redr"))

from redr.rashomon import membership_mask  # noqa: E402

OUT = ROOT / "results" / "diversity_summary"
C9 = ROOT / "results" / "checkpoint9" / "cross_objective"
C11 = ROOT / "results" / "checkpoint11" / "observation_noise"
C2 = ROOT / "redr" / "results" / "checkpoint2" / "s_curve"
EPSILONS = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, np.inf]
K = 15
REDUNDANT = 0.98

METHOD_COLOR = {
    "umap": "#0072B2",
    "infonce": "#009E73",
    "neg_tsne": "#D55E00",
    "nce": "#CC79A7",
    "pacmap": "#E69F00",
    "tsne": "#56B4E9",
    "isomap": "#332288",
    "pca": "#882255",
}
SOURCE_COLOR = {"u": "#0072B2", "v": "#D55E00", "joint": "#009E73"}
DATASET_COLOR = {
    "s_curve": "#0072B2",
    "swiss": "#D55E00",
    "s_curve_nuisance": "#882255",
}


def _finite_label(epsilon: float) -> str:
    if np.isinf(epsilon):
        return "all"
    text = f"{epsilon:g}"
    return text


def _load_candidates(dataset: str) -> pd.DataFrame:
    frames = []
    for path in sorted((C9 / dataset).glob("seed*/candidates.csv")):
        frame = pd.read_csv(path)
        frame["data_seed"] = int(path.parent.name.replace("seed", ""))
        frame["dataset"] = dataset
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _overlap_summary() -> pd.DataFrame:
    rows = []
    for dataset in ("s_curve", "swiss", "digits"):
        for path in sorted((C9 / dataset).glob("seed*/pairs.csv")):
            pairs = pd.read_csv(path)
            for relation, group in pairs.groupby("relation"):
                rows.append(
                    {
                        "dataset": dataset,
                        "data_seed": int(path.parent.name.replace("seed", "")),
                        "relation": relation,
                        "n_pairs": int(len(group)),
                        "mean_overlap_k15": float(group["overlap_k15"].mean()),
                        "median_overlap_k15": float(group["overlap_k15"].median()),
                        "redundant_pairs": int((group["overlap_k15"] >= REDUNDANT).sum()),
                    }
                )
    return pd.DataFrame(rows)


def _within_config_retention() -> pd.DataFrame:
    rows = []
    for dataset in ("s_curve", "swiss", "digits"):
        for path in sorted((C9 / dataset).glob("seed*/candidates.csv")):
            frame = pd.read_csv(path)
            for (method, config_id), group in frame.groupby(["method", "config_id"], sort=False):
                if not bool(group["loss_comparable"].all()):
                    continue
                losses = group["native_loss"].to_numpy(dtype=float)
                for epsilon in EPSILONS:
                    keep, best, tolerance = membership_mask(losses, float(epsilon))
                    rows.append(
                        {
                            "dataset": dataset,
                            "data_seed": int(path.parent.name.replace("seed", "")),
                            "method": method,
                            "config_id": config_id,
                            "epsilon": float(epsilon),
                            "n_candidates": int(len(group)),
                            "n_retained": int(keep.sum()),
                            "fraction_retained": float(keep.mean()),
                            "loss_reference": best,
                            "loss_tolerance": tolerance,
                            "relative_span": float((losses.max() - losses.min()) / max(abs(best), 1e-8)),
                        }
                    )
    return pd.DataFrame(rows)


def _consensus_gaps() -> pd.DataFrame:
    rows = []
    for path in sorted(C9.glob("*/*/consensus.csv")):
        frame = pd.read_csv(path)
        dataset = str(frame["dataset"].iloc[0])
        seed = int(frame["data_seed"].iloc[0])

        def score(rule: str) -> float:
            hit = frame.loc[frame["rule"].eq(rule), "intrinsic_triplet_balanced"]
            if hit.empty or pd.isna(hit.iloc[0]):
                return float("nan")
            return float(hit.iloc[0])

        def kept(rule: str) -> float:
            hit = frame.loc[frame["rule"].eq(rule), "n_kept"]
            if hit.empty:
                return float("nan")
            return float(hit.iloc[0])

        best = score("best_trust")
        full = score("full_comds")
        loco = score("full_locomds")
        hier = score("hierarchical_comds")
        hier_row = frame.loc[frame["rule"].eq("hierarchical_comds")]
        if hier_row.empty:
            note = "no hierarchical CoMDS row in the committed table"
        elif not np.isfinite(hier):
            note = "balanced triplet is blank for this dataset"
        else:
            note = "within-configuration 5% band, then CoMDS"
        rows.append(
            {
                "study": "checkpoint9",
                "dataset": dataset,
                "replication": seed,
                "full_minus_selected": full - best,
                "locomds_minus_selected": loco - best,
                "rashomon_minus_full": hier - full,
                "n_full": kept("full_comds"),
                "n_rashomon": kept("hierarchical_comds"),
                "rashomon_note": note,
                "selection": "maximum trustworthiness",
            }
        )

    for dataset in ("s_curve", "swiss", "digits"):
        frame = pd.read_csv(ROOT / "results" / "checkpoint8" / "natural_diversity" / dataset / "consensus.csv")

        def score(rule: str) -> float:
            hit = frame.loc[frame["rule"].eq(rule), "intrinsic_triplet_balanced"]
            if hit.empty or pd.isna(hit.iloc[0]):
                return float("nan")
            return float(hit.iloc[0])

        def kept(rule: str) -> float:
            return float(frame.loc[frame["rule"].eq(rule), "n_kept"].iloc[0])

        best = score("best_trust")
        full = score("unrestricted")
        loco = score("unrestricted_locomds")
        band = score("rashomon_0.05")
        rows.append(
            {
                "study": "checkpoint8",
                "dataset": dataset,
                "replication": 0,
                "full_minus_selected": full - best,
                "locomds_minus_selected": loco - best,
                "rashomon_minus_full": band - full,
                "n_full": kept("unrestricted"),
                "n_rashomon": kept("rashomon_0.05"),
                "rashomon_note": "5% band kept the same members as the unrestricted pool",
                "selection": "maximum trustworthiness",
            }
        )

    parametric = pd.read_csv(ROOT / "results" / "checkpoint6" / "parametric.csv")
    swiss = parametric.loc[parametric["dataset"].eq("swiss")].set_index("rule")
    full = float(swiss.loc["unrestricted_comds", "intrinsic_triplet_balanced"])
    band = float(swiss.loc["rashomon_uniform_comds", "intrinsic_triplet_balanced"])
    # best_* rows are the lowest native loss in each method, not a trustworthiness pick.
    rows.append(
        {
            "study": "checkpoint6",
            "dataset": "swiss",
            "replication": 0,
            "full_minus_selected": float("nan"),
            "locomds_minus_selected": float("nan"),
            "rashomon_minus_full": band - full,
            "n_full": float(swiss.loc["unrestricted_comds", "n_views"]),
            "n_rashomon": float(swiss.loc["rashomon_uniform_comds", "n_views"]),
            "rashomon_note": "uniform CoMDS on the 5% band; paper Swiss roll; no trustworthiness-selected score was stored",
            "selection": "not stored",
        }
    )

    planted = pd.read_csv(ROOT / "results" / "checkpoint4" / "complementary" / "sweep_all.csv")
    square = planted.loc[
        planted["condition"].eq("square")
        & planted["kind"].eq("comds")
        & planted["scheme"].eq("uniform")
        & planted["rule"].isin(["specialist", "best"])
    ]
    for replication, group in square.groupby("replication"):
        specialist = float(group.loc[group["rule"].eq("specialist"), "intrinsic_triplet_balanced"].iloc[0])
        best = float(group.loc[group["rule"].eq("best"), "intrinsic_triplet_balanced"].iloc[0])
        rows.append(
            {
                "study": "checkpoint4_planted",
                "dataset": "square",
                "replication": int(replication),
                "full_minus_selected": float("nan"),
                "locomds_minus_selected": float("nan"),
                "rashomon_minus_full": float("nan"),
                "planted_specialist_minus_best": specialist - best,
                "n_full": float("nan"),
                "n_rashomon": float("nan"),
                "rashomon_note": "planted control; best is the lowest structural-loss view, not a trustworthiness pick",
                "selection": "minimum structural loss",
            }
        )
    return pd.DataFrame(rows)


def _marker(row: pd.Series) -> str:
    spectrum = row["spectrum"] if "spectrum" in row and pd.notna(row["spectrum"]) else np.nan
    if row["method"] == "pca":
        return "D"
    if pd.notna(spectrum) and float(spectrum) == 1.0:
        return "P"
    knobs = [row.get("k"), row.get("perplexity"), row.get("n_neighbors")]
    knob = next((float(value) for value in knobs if pd.notna(value)), np.nan)
    if not np.isfinite(knob) or knob <= 10:
        return "o"
    if knob <= 15:
        return "s"
    return "^"


def _heatmap(candidates: pd.DataFrame, pairs: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    ids = candidates["embedding_id"].tolist()
    index = {item: position for position, item in enumerate(ids)}
    matrix = np.eye(len(ids), dtype=float)
    for row in pairs.itertuples(index=False):
        matrix[index[row.left], index[row.right]] = row.overlap_k15
        matrix[index[row.right], index[row.left]] = row.overlap_k15
    return matrix, ids


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _panel_label(axis, letter: str) -> None:
    axis.text(
        -0.08,
        1.06,
        letter,
        transform=axis.transAxes,
        fontsize=12,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def plot_main(overlap: pd.DataFrame, gaps: pd.DataFrame) -> None:
    _style()
    figure = plt.figure(figsize=(13.4, 10.4))
    grid = figure.add_gridspec(2, 2, hspace=0.38, wspace=0.30, left=0.055, right=0.985, top=0.95, bottom=0.06)

    _panel_a(figure.add_subplot(grid[0, 0]), overlap)
    _panel_b(figure, grid[0, 1])
    _panel_c(figure, grid[1, 0])
    _panel_d(figure.add_subplot(grid[1, 1]), gaps)

    figure.savefig(OUT / "main_figure.pdf")
    figure.savefig(OUT / "main_figure.png", dpi=300)
    plt.close(figure)


def _panel_a(axis, overlap: pd.DataFrame) -> None:
    candidates = pd.read_csv(C9 / "s_curve" / "seed5100" / "candidates.csv")
    pairs = pd.read_csv(C9 / "s_curve" / "seed5100" / "pairs.csv")
    matrix, _ids = _heatmap(candidates, pairs)
    image = axis.pcolormesh(
        np.arange(matrix.shape[0] + 1),
        np.arange(matrix.shape[1] + 1),
        matrix,
        cmap="cividis",
        vmin=0.25,
        vmax=1.0,
        shading="flat",
        rasterized=False,
    )
    methods = candidates["method"].tolist()
    boundaries = [0] + [index for index in range(1, len(methods)) if methods[index] != methods[index - 1]] + [len(methods)]
    for edge in boundaries[1:-1]:
        axis.axhline(edge, color="white", lw=0.6)
        axis.axvline(edge, color="white", lw=0.6)
    labels = []
    positions = []
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        labels.append(methods[start].replace("_", " "))
        positions.append((start + stop) / 2)
    axis.set_yticks(positions)
    axis.set_yticklabels(labels, fontsize=7)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, rotation=55, ha="right", fontsize=7)
    axis.set_xlim(0, matrix.shape[0])
    axis.set_ylim(matrix.shape[1], 0)
    axis.set_aspect("equal")
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.4)
    seed_row = overlap.loc[
        overlap["dataset"].eq("s_curve") & overlap["data_seed"].eq(5100)
    ].set_index("relation")
    axis.set_title(
        "S-curve, seed 5100\n"
        f"within {seed_row.loc['within_config', 'mean_overlap_k15']:.2f}   "
        f"between configs {seed_row.loc['between_config', 'mean_overlap_k15']:.2f}   "
        f"between algorithms {seed_row.loc['between_algorithm', 'mean_overlap_k15']:.2f}",
        loc="left",
        pad=8,
    )
    _panel_label(axis, "A")
    colorbar = axis.figure.colorbar(image, ax=axis, fraction=0.046, pad=0.02)
    colorbar.set_label("15-neighborhood Jaccard")
    colorbar.ax.tick_params(labelsize=7)


def _panel_b(figure, slot) -> None:
    nested = slot.subgridspec(1, 3, width_ratios=[1.15, 1.15, 0.92], wspace=0.42)
    s_curve = _load_candidates("s_curve")
    swiss = _load_candidates("swiss")
    left = figure.add_subplot(nested[0, 0])
    right = figure.add_subplot(nested[0, 1])
    inset = figure.add_subplot(nested[0, 2])
    _scatter_recovery(left, s_curve, "S-curve embeddings")
    _scatter_recovery(right, swiss, "Swiss-roll embeddings")
    _planted_inset(inset)
    _panel_label(left, "B")
    handles = [
        Line2D([0], [0], marker=marker, color="0.2", linestyle="none", markersize=5, label=label)
        for marker, label in (("o", "neighborhood ≤ 10"), ("s", "neighborhood 15"), ("^", "neighborhood ≥ 30"), ("P", "neg-t-SNE spectrum 1"), ("D", "PCA"))
    ]
    left.legend(handles=handles, frameon=False, fontsize=6, loc="lower left", title="configuration", title_fontsize=6)


def _scatter_recovery(axis, frame: pd.DataFrame, title: str) -> None:
    for row in frame.itertuples(index=False):
        axis.scatter(
            row.arc_triplet_accuracy,
            row.height_triplet_accuracy,
            s=16,
            marker=_marker(pd.Series(row._asdict())),
            color=METHOD_COLOR[row.method],
            alpha=0.85,
            linewidths=0,
            zorder=2,
        )
    for _seed, group in frame.groupby("data_seed"):
        chosen = group.loc[group["trustworthiness"].idxmax()]
        axis.scatter(
            chosen["arc_triplet_accuracy"],
            chosen["height_triplet_accuracy"],
            s=150,
            marker="*",
            color="black",
            linewidths=0,
            zorder=5,
        )
    axis.plot([0.45, 1.0], [0.45, 1.0], color="0.75", lw=0.5, zorder=0)
    axis.axhline(0.5, color="0.85", lw=0.4, zorder=0)
    axis.axvline(0.5, color="0.85", lw=0.4, zorder=0)
    axis.set_xlim(0.48, 1.02)
    axis.set_ylim(0.45, 0.78)
    axis.set_xlabel("Arc-triplet accuracy")
    axis.set_ylabel("Height-triplet accuracy")
    axis.set_title(title, loc="left")
    method_handles = [
        Line2D([0], [0], marker="o", color=color, linestyle="none", markersize=5, label=name.replace("_", " "))
        for name, color in METHOD_COLOR.items()
    ]
    method_handles.append(Line2D([0], [0], marker="*", color="black", linestyle="none", markersize=8, label="trust-selected"))
    axis.legend(handles=method_handles, frameon=False, fontsize=5.5, loc="upper right", ncol=2)


def _planted_inset(axis) -> None:
    frame = pd.read_csv(ROOT / "results" / "checkpoint4" / "complementary" / "candidates_all.csv")
    square = frame.loc[frame["condition"].eq("square")]
    for source, group in square.groupby("source"):
        axis.scatter(
            group["u_triplet"],
            group["v_triplet"],
            s=12,
            color=SOURCE_COLOR[source],
            alpha=0.75,
            linewidths=0,
            label=f"{source} view",
            zorder=2,
        )
    axis.set_xlim(0.42, 1.02)
    axis.set_ylim(0.42, 1.02)
    axis.set_xlabel("Planted u-triplet accuracy")
    axis.set_ylabel("Planted v-triplet accuracy")
    axis.set_title("Planted square views", loc="left")
    axis.plot([0.45, 1.0], [0.45, 1.0], color="0.75", lw=0.5, zorder=0)
    axis.legend(frameon=False, fontsize=6, loc="lower left")


def _panel_c(figure, slot) -> None:
    membership = pd.read_csv(C11 / "membership.csv")
    clean = membership.loc[np.isclose(membership["sigma"], 0.0)].copy()
    candidates = pd.read_csv(C11 / "candidates.csv")
    se = float(candidates.loc[np.isclose(candidates["sigma"], 0.0), "reference_loss_se"].mean())
    grouped = clean.groupby("epsilon", sort=True)
    order = sorted(grouped.groups, key=lambda value: float(value))
    positions = np.arange(len(order))
    labels = [_finite_label(float(value)) for value in order]
    specs = (
        ("fraction_retained", "Retained fraction", (0, 1.08)),
        ("distinct_solutions", "Distinct after Procrustes", (0, 26)),
        ("mean_procrustes", "Mean pairwise Procrustes RMSE", (0, 0.40)),
        ("mean_neighborhood_disagreement", "Mean neighborhood disagreement", (0, 0.40)),
    )
    nested = slot.subgridspec(2, 2, hspace=0.55, wspace=0.38)
    axes = [figure.add_subplot(nested[index // 2, index % 2]) for index in range(4)]
    unresolved = [index for index, epsilon in enumerate(order) if float(epsilon) <= 0.005]
    for axis, (column, title, ylim) in zip(axes, specs):
        means = grouped[column].mean().reindex(order)
        stds = grouped[column].std(ddof=1).reindex(order)
        axis.axvspan(unresolved[0] - 0.45, unresolved[-1] + 0.45, color="#f6d6d6", zorder=0)
        axis.errorbar(
            positions,
            means.to_numpy(),
            yerr=stds.to_numpy(),
            fmt="o-",
            color="#0072B2",
            ms=3.5,
            lw=1.0,
            capsize=2,
            zorder=2,
        )
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
        axis.set_ylim(*ylim)
        axis.set_title(title, loc="left", fontsize=8)
        axis.set_xlabel("Epsilon")
    axes[0].set_title(f"Retained fraction\nshade: band < loss SE {se:.4f}", loc="left", fontsize=8)
    axes[1].text(0.98, 0.08, "of 25 restarts", transform=axes[1].transAxes, ha="right", fontsize=6, color="0.35")
    _panel_label(axes[0], "C")


def _panel_d(axis, gaps: pd.DataFrame) -> None:
    trained = gaps.loc[gaps["study"].ne("checkpoint4_planted")].copy()
    planted = gaps.loc[gaps["study"].eq("checkpoint4_planted")]
    columns = (
        ("full_minus_selected", "Full CoMDS\n− selected"),
        ("locomds_minus_selected", "LoCoMDS\n− selected"),
        ("rashomon_minus_full", "Rashomon CoMDS\n− full CoMDS"),
    )
    study_marker = {"checkpoint9": "o", "checkpoint8": "s", "checkpoint6": "^"}
    rng = np.random.default_rng(0)
    for position, (column, _label) in enumerate(columns):
        part = trained.loc[trained[column].notna()]
        for row_index, row in enumerate(part.itertuples(index=False)):
            jitter = float(rng.uniform(-0.12, 0.12))
            axis.scatter(
                position + jitter,
                getattr(row, column),
                s=28,
                marker=study_marker[row.study],
                color=DATASET_COLOR.get(row.dataset, "0.4"),
                edgecolor="black",
                linewidths=0.3,
                zorder=3,
            )
    axis.scatter(
        np.full(len(planted), 3.0) + rng.uniform(-0.08, 0.08, len(planted)),
        planted["planted_specialist_minus_best"],
        s=28,
        marker="D",
        color="#009E73",
        edgecolor="black",
        linewidths=0.3,
        zorder=3,
    )
    axis.axhline(0, color="0.45", lw=0.7)
    axis.axvspan(2.55, 3.45, color="#e5f4ef", zorder=0)
    axis.set_xticks([0, 1, 2, 3])
    axis.set_xticklabels(
        ["Full CoMDS\n− trust-selected", "LoCoMDS\n− trust-selected", "Rashomon CoMDS\n− full CoMDS", "Planted specialist\n− best view"],
        fontsize=7,
    )
    axis.set_ylabel("Paired difference in balanced triplet accuracy")
    axis.set_xlim(-0.55, 3.55)
    axis.set_ylim(-0.15, 0.20)
    handles = [
        Line2D([0], [0], marker="o", color="#0072B2", linestyle="none", label="S-curve"),
        Line2D([0], [0], marker="o", color="#D55E00", linestyle="none", label="Swiss roll"),
        Line2D([0], [0], marker="o", color="#882255", linestyle="none", label="S-curve nuisance"),
        Line2D([0], [0], marker="o", color="0.2", linestyle="none", label="Checkpoint 9"),
        Line2D([0], [0], marker="s", color="0.2", linestyle="none", label="Checkpoint 8"),
        Line2D([0], [0], marker="^", color="0.2", linestyle="none", label="Checkpoint 6"),
        Line2D([0], [0], marker="D", color="#009E73", linestyle="none", label="Planted square"),
    ]
    axis.legend(handles=handles, frameon=False, fontsize=6, loc="upper left", ncol=2)
    _panel_label(axis, "D")
    axis.set_title("Each point is one replication", loc="left")


def _pointwise_jaccard(left: np.ndarray, right: np.ndarray) -> float:
    total = 0.0
    for row_left, row_right in zip(left, right):
        inter = len(set(row_left.tolist()) & set(row_right.tolist()))
        total += inter / (2 * K - inter)
    return float(total / len(left))


def _knn(embedding: np.ndarray) -> np.ndarray:
    model = NearestNeighbors(n_neighbors=K + 1, metric="euclidean")
    model.fit(np.asarray(embedding, dtype=float))
    indices = model.kneighbors(return_distance=False)[:, 1:]
    return indices


def _display_align(embedding: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = np.asarray(embedding, dtype=float)
    reference = np.asarray(target, dtype=float)
    source = source - source.mean(axis=0)
    reference = reference - reference.mean(axis=0)
    source = source / np.sqrt(np.mean(np.sum(source * source, axis=1)))
    reference = reference / np.sqrt(np.mean(np.sum(reference * reference, axis=1)))
    rotation, _scale = orthogonal_procrustes(source, reference)
    return source @ rotation


def _recover_intrinsic() -> tuple[np.ndarray, np.ndarray]:
    context = np.load(C2 / "context.npz")
    raw, parameter = make_s_curve(n_samples=400, noise=0.05, random_state=0)
    scaled = StandardScaler().fit_transform(np.asarray(raw, dtype=float))
    if not np.allclose(scaled, context["X"], atol=1e-5):
        raise RuntimeError("Checkpoint 2 context does not match make_s_curve(seed=0)")
    generator = np.random.RandomState(0)
    arc = np.squeeze(3 * np.pi * (generator.rand(1, 400) - 0.5))
    height = np.squeeze(2.0 * generator.rand(1, 400))
    if not np.allclose(arc, parameter):
        raise RuntimeError("Recovered arc does not match make_s_curve")
    if not np.allclose(arc, context["color"], atol=1e-6):
        raise RuntimeError("Recovered arc does not match stored color")
    return arc.astype(float), height.astype(float)


def plot_gallery() -> pd.DataFrame:
    arc, height = _recover_intrinsic()
    intrinsic = np.column_stack([arc, height])
    store = np.load(C2 / "candidates.npz")
    ids = [str(item) for item in store["ids"]]
    embeddings = {name: store["embeddings"][index] for index, name in enumerate(ids)}
    frame = pd.read_csv(C2 / "candidates.csv").set_index("embedding_id")
    umap = frame.loc[(frame["method"].eq("umap")) & np.isclose(frame["lambda_pca"], 0.0)].copy()
    keep, _best, _tolerance = membership_mask(umap["native_loss"].to_numpy(dtype=float), 0.05)
    retained = umap.loc[keep]
    lowest_id = str(retained["native_loss"].idxmin())
    graphs = {name: _knn(embeddings[name]) for name in retained.index}
    overlaps = {
        name: _pointwise_jaccard(graphs[lowest_id], graphs[name])
        for name in retained.index
        if name != lowest_id
    }
    different_id = min(overlaps, key=overlaps.get)
    trust_id = str(frame["trustworthiness"].idxmax())
    consensus = pd.read_csv(C2 / "fits" / "c8dcda33a8501b95" / "gspace.csv", header=None).to_numpy(dtype=float)
    panels = (
        (embeddings[lowest_id], "Lowest UMAP loss\nλ = 0, ε = 0.05"),
        (embeddings[different_id], "Most different retained\nUMAP λ = 0"),
        (embeddings[trust_id], "Highest trustworthiness"),
        (consensus, "Full-pool CoMDS\n27 mixed-objective views"),
        (intrinsic, "Noiseless intrinsic\ncoordinates"),
    )
    _style()
    figure, axes = plt.subplots(2, 5, figsize=(12.4, 5.4), constrained_layout=True)
    arc_norm = plt.Normalize(arc.min(), arc.max())
    height_norm = plt.Normalize(height.min(), height.max())
    aligned = [_display_align(embedding, intrinsic) for embedding, _title in panels]
    aligned[-1] = _display_align(intrinsic, intrinsic)
    for column, ((_embedding, title), coordinates) in enumerate(zip(panels, aligned)):
        axes[0, column].scatter(coordinates[:, 0], coordinates[:, 1], c=arc, cmap="viridis", norm=arc_norm, s=6, linewidths=0)
        axes[1, column].scatter(coordinates[:, 0], coordinates[:, 1], c=height, cmap="coolwarm", norm=height_norm, s=6, linewidths=0)
        axes[0, column].set_title(title, fontsize=8)
        for row in (0, 1):
            axes[row, column].set_aspect("equal")
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
            for spine in axes[row, column].spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.4)
    axes[0, 0].set_ylabel("Colored by arc", fontsize=8)
    axes[1, 0].set_ylabel("Colored by height", fontsize=8)
    figure.colorbar(plt.cm.ScalarMappable(norm=arc_norm, cmap="viridis"), ax=axes[0, :], fraction=0.015, pad=0.01, label="arc")
    figure.colorbar(plt.cm.ScalarMappable(norm=height_norm, cmap="coolwarm"), ax=axes[1, :], fraction=0.015, pad=0.01, label="height")
    figure.savefig(OUT / "embedding_gallery.pdf")
    figure.savefig(OUT / "embedding_gallery.png", dpi=300)
    plt.close(figure)
    return pd.DataFrame(
        [
            {
                "role": "lowest_umap_loss",
                "embedding_id": lowest_id,
                "native_loss": float(frame.loc[lowest_id, "native_loss"]),
                "trustworthiness": float(frame.loc[lowest_id, "trustworthiness"]),
                "overlap_k15_to_lowest": 1.0,
                "n_retained_same_objective": int(keep.sum()),
            },
            {
                "role": "most_different_retained",
                "embedding_id": different_id,
                "native_loss": float(frame.loc[different_id, "native_loss"]),
                "trustworthiness": float(frame.loc[different_id, "trustworthiness"]),
                "overlap_k15_to_lowest": float(overlaps[different_id]),
                "n_retained_same_objective": int(keep.sum()),
            },
            {
                "role": "highest_trustworthiness",
                "embedding_id": trust_id,
                "native_loss": float(frame.loc[trust_id, "native_loss"]),
                "trustworthiness": float(frame.loc[trust_id, "trustworthiness"]),
                "overlap_k15_to_lowest": float("nan"),
                "n_retained_same_objective": int(keep.sum()),
            },
        ]
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    overlap = _overlap_summary()
    retention = _within_config_retention()
    gaps = _consensus_gaps()
    membership = pd.read_csv(C11 / "membership.csv")
    clean = membership.loc[np.isclose(membership["sigma"], 0.0)]
    epsilon_summary = (
        clean.groupby("epsilon")[
            ["fraction_retained", "n_retained", "distinct_solutions", "mean_procrustes", "mean_neighborhood_disagreement", "loss_tolerance"]
        ]
        .agg(["mean", "std"])
    )
    epsilon_summary.columns = ["_".join(item) for item in epsilon_summary.columns]
    overlap.to_csv(OUT / "overlap_by_replication.csv", index=False)
    retention.to_csv(OUT / "within_config_retention.csv", index=False)
    gaps.to_csv(OUT / "paired_differences.csv", index=False)
    epsilon_summary.to_csv(OUT / "epsilon_sigma0.csv")
    recovery_rows = []
    for dataset in ("s_curve", "swiss"):
        frame = _load_candidates(dataset)
        for method, group in frame.groupby("method"):
            recovery_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "n": int(len(group)),
                    "arc_median": float(group["arc_triplet_accuracy"].median()),
                    "arc_min": float(group["arc_triplet_accuracy"].min()),
                    "arc_max": float(group["arc_triplet_accuracy"].max()),
                    "height_median": float(group["height_triplet_accuracy"].median()),
                    "height_min": float(group["height_triplet_accuracy"].min()),
                    "height_max": float(group["height_triplet_accuracy"].max()),
                }
            )
    pd.DataFrame(recovery_rows).to_csv(OUT / "axis_recovery.csv", index=False)
    gallery = plot_gallery()
    gallery.to_csv(OUT / "gallery_selection.csv", index=False)
    plot_main(overlap, gaps)
    band = retention.loc[np.isclose(retention["epsilon"], 0.05)]
    print("within-config retention at 0.05", float(band["fraction_retained"].mean()), "groups below 1", int((band["fraction_retained"] < 1).sum()), "of", len(band))
    print(overlap.groupby(["dataset", "relation"])["mean_overlap_k15"].mean().round(4))
    print(gaps.round(4).to_string(index=False))
    print(gallery.to_string(index=False))
    print(epsilon_summary.round(4).to_string())


if __name__ == "__main__":
    main()
