"""Checkpoint 14 diagnostic pilot. No consensus fit unless the frozen gate passes.

The gate is experiments/study17_reliability/config.yaml, copied into
redr.reliability. A statistic passes only when the epsilon-0.05 subset beats
the observation distances, the trustworthiness-selected embedding, and the
same statistic on the unrestricted pool, on enough independent datasets.
Latent coordinates are used after the embeddings are fit.

    PYTHONPATH=redr python redr/scripts/run_checkpoint14.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import pairwise_distances

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "redr"))

from redr.diversity import pairwise_procrustes  # noqa: E402
from redr.intrinsic import balance_axes  # noqa: E402
from redr.manifolds import generate_s_curve  # noqa: E402
from redr.neighbor_stress import fit_neighbor_stress  # noqa: E402
from redr.rashomon import membership_mask  # noqa: E402
from redr.reliability import (  # noqa: E402
    GATE_EPSILON,
    GATE_MIN_REPLICATIONS,
    appendix_psi,
    average_precision,
    candidate_edges,
    distance_iqr,
    distance_mad,
    distance_stack,
    distance_variance,
    edge_values,
    entry_epsilons,
    equation5_psi,
    latent_neighbor_labels,
    published_code_score,
    restriction_helps,
    scale_adjusted_error,
    squared_distance_variance,
    support_matrix,
)

OUT = ROOT / "results" / "checkpoint14" / "reliability"
EXPLORATORY = (14000, 14001, 14002, 14003, 14004)
CONFIRMATION = (14010, 14011, 14012)
N_SAMPLES = 150
NOISE = 0.05
K = 15
M = 40
EPSILONS = (0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, np.inf)
PSI_PENALTY = 1.0
FIT_BUDGET = 150
ELIGIBLE = ("tsne", "stress_penalty_0")
STATS = (
    "support",
    "neg_distance_variance",
    "neg_squared_variance",
    "neg_mad",
    "neg_iqr",
    "neg_equation5",
    "neg_appendix",
    "neg_published_code",
)


def _dataset(seed: int) -> dict:
    drawn = generate_s_curve(N_SAMPLES, noise=NOISE, random_state=seed)
    intrinsic = balance_axes(np.column_stack([drawn["arc_length"], drawn["height"]]))
    return {"X": np.asarray(drawn["X"], dtype=float), "intrinsic": intrinsic, "seed": seed}


def _upper_mean(matrix: np.ndarray) -> float:
    if matrix.shape[0] < 2:
        return float("nan")
    iu = np.triu_indices(matrix.shape[0], 1)
    return float(np.mean(matrix[iu]))


def _half(items: list) -> tuple[list, list] | None:
    mid = len(items) // 2
    if mid < 2 or len(items) - mid < 1:
        return None
    return items[:mid], items[mid:]


def _scores(embeddings: list[np.ndarray], edges: np.ndarray) -> dict[str, np.ndarray]:
    """Higher scores are the ones average precision treats as more reliable."""
    if len(embeddings) < 2:
        empty = np.full(len(edges), np.nan)
        return {name: empty for name in STATS}
    stack = distance_stack(embeddings)
    support = support_matrix(embeddings, K)
    parts = _half(embeddings)
    if parts is None:
        equation = np.full(len(edges), np.nan)
        appendix = np.full(len(edges), np.nan)
    else:
        equation = equation5_psi(parts[0], parts[1], edges, PSI_PENALTY)
        appendix = appendix_psi(parts[0], parts[1], edges, PSI_PENALTY)
    return {
        "support": edge_values(support, edges),
        "neg_distance_variance": -edge_values(distance_variance(stack), edges),
        "neg_squared_variance": -edge_values(squared_distance_variance(stack), edges),
        "neg_mad": -edge_values(distance_mad(stack), edges),
        "neg_iqr": -edge_values(distance_iqr(stack), edges),
        "neg_equation5": -equation,
        "neg_appendix": -appendix,
        "neg_published_code": -published_code_score(embeddings, edges),
    }


def _error_association(embeddings: list[np.ndarray], edges: np.ndarray, intrinsic: np.ndarray) -> dict:
    from scipy.stats import spearmanr

    stack = distance_stack(embeddings)
    median = np.median(stack, axis=0)
    latent = distance_stack([intrinsic])[0]
    error = scale_adjusted_error(edge_values(median, edges), edge_values(latent, edges))
    out = {}
    for name, matrix in (
        ("distance_variance", distance_variance(stack)),
        ("squared_distance_variance", squared_distance_variance(stack)),
        ("mad", distance_mad(stack)),
        ("iqr", distance_iqr(stack)),
    ):
        values = edge_values(matrix, edges)
        if np.nanstd(values) < 1e-12 or np.nanstd(error) < 1e-12:
            out[name] = float("nan")
        else:
            out[name] = float(spearmanr(values, error).correlation)
    out["mean_scale_adjusted_error"] = float(np.mean(error))
    return out


def evaluate_family(family: str, embeddings: list[np.ndarray], losses: np.ndarray, data: dict) -> list[dict]:
    edges = candidate_edges(data["X"], M)
    labels = latent_neighbor_labels(data["intrinsic"], edges, K)
    high = pairwise_distances(data["X"])
    observation = -edge_values(high, edges)
    trusts = [float(trustworthiness(data["X"], embedding, n_neighbors=10)) for embedding in embeddings]
    selected = embeddings[int(np.argmax(trusts))]
    selected_distance = distance_stack([selected])[0]
    selected_score = -edge_values(selected_distance, edges)
    ap_observation = average_precision(labels, observation)
    ap_selected = average_precision(labels, selected_score)
    rows = []
    thresholds = list(EPSILONS) + [float(value) for value in entry_epsilons(losses)]
    seen = set()
    for epsilon in thresholds:
        key = round(float(epsilon), 10)
        if key in seen:
            continue
        seen.add(key)
        keep, best, tolerance = membership_mask(losses, float(epsilon))
        retained = [embeddings[i] for i, flag in enumerate(np.asarray(keep)) if flag]
        fraction = float(np.mean(keep))
        procrustes = _upper_mean(pairwise_procrustes(retained)) if len(retained) >= 2 else float("nan")
        scores = _scores(retained, edges)
        unrestricted = _scores(embeddings, edges)
        association = _error_association(retained, edges, data["intrinsic"]) if len(retained) >= 2 else {}
        for name in STATS:
            row = {
                "family": family,
                "data_seed": data["seed"],
                "epsilon": float(epsilon),
                "on_grid": bool(any(np.isclose(float(epsilon), item) for item in EPSILONS)),
                "statistic": name,
                "n_pool": len(embeddings),
                "n_retained": int(np.sum(keep)),
                "fraction_retained": fraction,
                "loss_min": float(np.min(losses)),
                "loss_span": float((np.max(losses) - np.min(losses)) / max(abs(float(np.min(losses))), 1e-8)),
                "loss_tolerance": float(tolerance),
                "mean_procrustes": procrustes,
                "ap_restricted": average_precision(labels, scores[name]),
                "ap_unrestricted": average_precision(labels, unrestricted[name]),
                "ap_observation": ap_observation,
                "ap_selected": ap_selected,
                "selected_trustworthiness": float(np.max(trusts)),
                "spearman_variance_vs_error": association.get("distance_variance", float("nan")),
                "spearman_squared_variance_vs_error": association.get("squared_distance_variance", float("nan")),
                "positive_rate": float(np.mean(labels)),
            }
            row["gate_pass"] = bool(np.isclose(float(epsilon), GATE_EPSILON) and restriction_helps(row))
            rows.append(row)
    return rows


def fit_dataset(seed: int, store: dict, eligible_only: bool = False) -> tuple[dict, list[dict]]:
    data = _dataset(seed)
    catalog = []
    groups: dict[str, tuple[list[np.ndarray], list[float]]] = {}

    def add(family: str, embedding: np.ndarray, loss: float, detail: str, seconds: float) -> None:
        catalog.append(
            {
                "data_seed": seed,
                "family": family,
                "detail": detail,
                "loss": float(loss),
                "seconds": seconds,
                "trustworthiness": float(trustworthiness(data["X"], embedding, n_neighbors=10)),
            }
        )
        embeddings, losses = groups.setdefault(family, ([], []))
        embeddings.append(np.asarray(embedding, dtype=np.float32))
        losses.append(float(loss))
        store[f"{seed}_{family}_{len(embeddings) - 1}"] = np.asarray(embedding, dtype=np.float32)

    for init in range(6):
        started = time.perf_counter()
        model = TSNE(
            n_components=2,
            perplexity=15,
            init="random",
            learning_rate="auto",
            max_iter=300,
            random_state=seed * 100 + init,
            method="barnes_hut",
        )
        embedding = model.fit_transform(data["X"])
        add("tsne", embedding, float(model.kl_divergence_), f"init{init}", time.perf_counter() - started)

    for init in range(6):
        started = time.perf_counter()
        embedding, loss = fit_neighbor_stress(
            data["X"], k=K, penalty=0.0, init_seed=seed * 100 + init, negative_seed=seed
        )
        add("stress_penalty_0", embedding, loss, f"init{init}", time.perf_counter() - started)

    if eligible_only:
        return groups, catalog

    for penalty in (0.1, 1.0, 5.0):
        family = f"stress_penalty_{penalty:g}"
        for init in range(2):
            started = time.perf_counter()
            embedding, loss = fit_neighbor_stress(
                data["X"],
                k=K,
                penalty=penalty,
                init_seed=seed * 100 + init,
                negative_seed=seed,
            )
            add(family, embedding, loss, f"init{init}", time.perf_counter() - started)

    for k in (8, 30):
        family = f"stress_k{k}"
        for init in range(2):
            started = time.perf_counter()
            embedding, loss = fit_neighbor_stress(
                data["X"], k=k, penalty=0.0, init_seed=seed * 100 + init, negative_seed=seed + k
            )
            add(family, embedding, loss, f"init{init}", time.perf_counter() - started)
    return groups, catalog


def planted_controls(seed: int) -> list[dict]:
    data = _dataset(seed)
    intrinsic = data["intrinsic"]
    edges = candidate_edges(data["X"], M)
    labels = latent_neighbor_labels(intrinsic, edges, K)
    generator = np.random.default_rng(seed)
    arc = np.column_stack([intrinsic[:, 0], np.zeros(len(intrinsic))])
    height = np.column_stack([np.zeros(len(intrinsic)), intrinsic[:, 1]])
    regimes = {
        "shared_distortion": [arc + generator.normal(scale=1e-4, size=arc.shape) for _ in range(6)],
        "independent_noise": [intrinsic + generator.normal(scale=0.05, size=intrinsic.shape) for _ in range(8)],
        "complementary": [arc + generator.normal(scale=0.02, size=arc.shape) for _ in range(3)]
        + [height + generator.normal(scale=0.02, size=height.shape) for _ in range(3)],
    }
    rows = []
    observation = -edge_values(pairwise_distances(data["X"]), edges)
    for name, embeddings in regimes.items():
        scores = _scores(embeddings, edges)
        for statistic, values in scores.items():
            rows.append(
                {
                    "data_seed": seed,
                    "regime": name,
                    "statistic": statistic,
                    "average_precision": average_precision(labels, values),
                    "positive_rate": float(np.mean(labels)),
                    "ap_observation": average_precision(labels, observation),
                }
            )
        if name == "complementary":
            within_arc = _scores(embeddings[:3], edges)["support"]
            within_height = _scores(embeddings[3:], edges)["support"]
            rows.append(
                {
                    "data_seed": seed,
                    "regime": "complementary_arc_only",
                    "statistic": "support",
                    "average_precision": average_precision(labels, within_arc),
                    "positive_rate": float(np.mean(labels)),
                    "ap_observation": average_precision(labels, observation),
                }
            )
            rows.append(
                {
                    "data_seed": seed,
                    "regime": "complementary_height_only",
                    "statistic": "support",
                    "average_precision": average_precision(labels, within_height),
                    "positive_rate": float(np.mean(labels)),
                    "ap_observation": average_precision(labels, observation),
                }
            )
    return rows


def _passes(frame: pd.DataFrame, family: str) -> pd.DataFrame:
    part = frame.loc[
        frame["family"].eq(family)
        & np.isclose(frame["epsilon"], GATE_EPSILON)
        & frame["on_grid"]
    ]
    return (
        part.groupby("statistic")["gate_pass"]
        .agg(passes="sum", replications="count")
        .reset_index()
        .assign(family=family)
    )


def plot_figures(metrics: pd.DataFrame, controls: pd.DataFrame) -> None:
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True)
    for axis, family, title in (
        (axes[0], "tsne", "t-SNE restarts"),
        (axes[1], "stress_penalty_0", "Neighbor-stress restarts"),
    ):
        part = metrics.loc[metrics["family"].eq(family) & metrics["on_grid"] & np.isfinite(metrics["epsilon"])]
        grid = part.loc[np.isfinite(part["epsilon"])]
        # inf is finite? np.isfinite(inf) is False. Plot grid epsilons that are finite plus a last point.
        finite = grid.loc[np.isfinite(grid["epsilon"])]
        for statistic, color in (
            ("support", "#0072B2"),
            ("neg_squared_variance", "#D55E00"),
            ("neg_distance_variance", "#009E73"),
            ("neg_equation5", "#882255"),
        ):
            summary = finite.loc[finite["statistic"].eq(statistic)].groupby("epsilon")["ap_restricted"].mean()
            axis.plot(summary.index, summary.values, marker="o", ms=3.5, color=color, label=statistic.replace("neg_", "−"))
        observation = finite.groupby("epsilon")["ap_observation"].mean().iloc[0]
        selected = finite.groupby("epsilon")["ap_selected"].mean().iloc[0]
        axis.axhline(observation, color="0.35", ls="--", lw=0.8, label="observation distance")
        axis.axhline(selected, color="0.55", ls=":", lw=0.8, label="trust-selected")
        axis.set_xscale("symlog", linthresh=0.001)
        axis.set_xlabel("Epsilon")
        axis.set_ylabel("Average precision")
        axis.set_title(title)
        axis.set_ylim(0, 1)
    axes[1].legend(frameon=False, fontsize=6, loc="lower right")
    figure.savefig(OUT / "epsilon_precision.pdf")
    figure.savefig(OUT / "epsilon_precision.png", dpi=200)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.2, 3.4), constrained_layout=True)
    order = ["shared_distortion", "independent_noise", "complementary"]
    statistics = ["support", "neg_distance_variance", "neg_squared_variance"]
    width = 0.25
    x = np.arange(len(order))
    for offset, statistic in enumerate(statistics):
        means = [
            controls.loc[controls["regime"].eq(regime) & controls["statistic"].eq(statistic), "average_precision"].mean()
            for regime in order
        ]
        axis.bar(x + (offset - 1) * width, means, width=width, label=statistic.replace("neg_", "−"))
    axis.axhline(controls["positive_rate"].mean(), color="0.4", ls="--", lw=0.8, label="prevalence")
    axis.set_xticks(x)
    axis.set_xticklabels(["shared collapse", "independent noise", "complementary axes"])
    axis.set_ylabel("Average precision")
    axis.set_ylim(0, 1)
    axis.legend(frameon=False, fontsize=7)
    figure.savefig(OUT / "planted_controls.pdf")
    figure.savefig(OUT / "planted_controls.png", dpi=200)
    plt.close(figure)


def run(seeds: tuple[int, ...], eligible_only: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    fit_rows = []
    control_rows = []
    store = {}
    for seed in seeds:
        print(f"dataset {seed}", flush=True)
        groups, catalog = fit_dataset(seed, store, eligible_only=eligible_only)
        fit_rows.extend(catalog)
        for family, (embeddings, losses) in groups.items():
            metric_rows.extend(evaluate_family(family, embeddings, np.asarray(losses), _dataset(seed)))
        control_rows.extend(planted_controls(seed))
    if store:
        np.savez_compressed(OUT / "embeddings.npz", **store)
    return pd.DataFrame(metric_rows), pd.DataFrame(fit_rows), pd.DataFrame(control_rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    metrics, fits, controls = run(EXPLORATORY)
    if len(fits) > FIT_BUDGET:
        raise RuntimeError(f"{len(fits)} fits exceed the budget of {FIT_BUDGET}")
    gate = pd.concat([_passes(metrics, family) for family in ELIGIBLE], ignore_index=True)
    exploratory_hit = bool((gate["passes"] >= GATE_MIN_REPLICATIONS).any())
    confirmation_note = "not run"
    if exploratory_hit:
        print("exploratory gate hit; running confirmation seeds", flush=True)
        extra_metrics, extra_fits, extra_controls = run(CONFIRMATION, eligible_only=True)
        if len(fits) + len(extra_fits) > FIT_BUDGET:
            raise RuntimeError("confirmation would exceed the fit budget")
        metrics = pd.concat([metrics, extra_metrics], ignore_index=True)
        fits = pd.concat([fits, extra_fits], ignore_index=True)
        controls = pd.concat([controls, extra_controls], ignore_index=True)
        confirmation = metrics.loc[metrics["data_seed"].isin(CONFIRMATION)]
        confirmation_gate = pd.concat([_passes(confirmation, family) for family in ELIGIBLE], ignore_index=True)
        confirmation_note = "ran"
        confirmed = bool((confirmation_gate["passes"] >= 2).any())
    else:
        confirmation_gate = pd.DataFrame()
        confirmed = False
    # Frozen with the unit tests, before this pilot: squared-distance variance
    # ranks latent length under isotropic noise, and distance variance does not.
    # That mechanism does not use a loss band. A failed gate is therefore
    # REFORMULATE. A gate that fails its confirmation split is STOP.
    if confirmed:
        decision = "ADVANCE"
    elif exploratory_hit:
        decision = "STOP THIS HYPOTHESIS"
    else:
        decision = "REFORMULATE"
    payload = {
        "decision": decision,
        "exploratory_gate_hit": exploratory_hit,
        "confirmation": confirmation_note,
        "n_fits": int(len(fits)),
        "fit_budget": FIT_BUDGET,
        "eligible_families": list(ELIGIBLE),
        "gate_epsilon": GATE_EPSILON,
        "gate_table": gate.to_dict(orient="records"),
    }
    (OUT / "diagnostic_gate.json").write_text(json.dumps(payload, indent=2))
    metrics.to_csv(OUT / "epsilon_metrics.csv", index=False)
    fits.to_csv(OUT / "fits.csv", index=False)
    controls.to_csv(OUT / "planted_controls.csv", index=False)
    gate.to_csv(OUT / "gate_counts.csv", index=False)
    plot_figures(metrics.loc[metrics["data_seed"].isin(EXPLORATORY)], controls.loc[controls["data_seed"].isin(EXPLORATORY)])
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
