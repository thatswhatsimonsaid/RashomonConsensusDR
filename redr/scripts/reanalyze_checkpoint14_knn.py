"""Rescore Checkpoint 14 after the nearest-neighbor correction.

Stored embeddings are the original pilot outputs. Their evaluation uses the
corrected k nearest neighbors. Neighbor-stress training used the old helper,
so those families are also refit under the same seeds and iteration counts.
That refit is a matched-protocol rerun, not a claim that the stored arrays
were produced by the corrected objective. t-SNE training does not use the
helper. The t-SNE arrays are the original outputs.

    PYTHONPATH=redr python redr/scripts/reanalyze_checkpoint14_knn.py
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
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "redr"))
sys.path.insert(0, str(ROOT / "redr" / "scripts"))

from redr.metrics import knn_indices  # noqa: E402
from redr.neighbor_stress import fit_neighbor_stress  # noqa: E402
from redr.reliability import GATE_EPSILON, restriction_helps  # noqa: E402
from run_checkpoint14 import (  # noqa: E402
    ELIGIBLE,
    K,
    evaluate_family,
    planted_controls,
    _dataset,
)

OLD = ROOT / "results" / "checkpoint14" / "reliability"
OUT = ROOT / "results" / "checkpoint16" / "knn_audit"
SEEDS = (14000, 14001, 14002, 14003, 14004)


def historical_knn(x: np.ndarray, k: int) -> np.ndarray:
    """The pre-correction call: no query, then drop the first column."""
    model = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(np.asarray(x, dtype=float))
    return model.kneighbors(return_distance=False)[:, 1:]


def _pointwise_jaccard(left: np.ndarray, right: np.ndarray) -> float:
    scores = []
    k = left.shape[1]
    for a, b in zip(left, right):
        inter = len(set(a.tolist()) & set(b.tolist()))
        scores.append(inter / (2 * k - inter))
    return float(np.mean(scores))


def _shift_row(seed: int, source: str, matrix: np.ndarray, k: int) -> dict:
    old = historical_knn(matrix, k)
    new = knn_indices(matrix, k)
    shared = np.mean([len(set(a.tolist()) & set(b.tolist())) / k for a, b in zip(old, new)])
    return {
        "data_seed": seed,
        "source": source,
        "k": k,
        "mean_shared_fraction": float(shared),
        "mean_pointwise_jaccard": _pointwise_jaccard(old, new),
    }


def _sensitivity() -> pd.DataFrame:
    archive = np.load(OLD / "embeddings.npz")
    rows = []
    for seed in SEEDS:
        data = _dataset(seed)
        for name, matrix in (("ambient", data["X"]), ("intrinsic", data["intrinsic"])):
            for k in (15, 40):
                rows.append(_shift_row(seed, name, matrix, k))
        embedding = np.asarray(archive[f"{seed}_tsne_0"], dtype=float)
        rows.append(_shift_row(seed, "tsne_init0", embedding, 15))
    return pd.DataFrame(rows)


def _load_stored() -> dict[tuple[int, str], tuple[list[np.ndarray], np.ndarray]]:
    archive = np.load(OLD / "embeddings.npz")
    fits = pd.read_csv(OLD / "fits.csv")
    groups = {}
    for (seed, family), part in fits.groupby(["data_seed", "family"], sort=False):
        embeddings = [np.asarray(archive[f"{int(seed)}_{family}_{i}"], dtype=float) for i in range(len(part))]
        groups[(int(seed), family)] = (embeddings, part["loss"].to_numpy(dtype=float))
    return groups


def _score_groups(groups: dict, label: str) -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        data = _dataset(seed)
        families = sorted({family for key, family in groups if key == seed})
        for family in families:
            embeddings, losses = groups[(seed, family)]
            scored = evaluate_family(family, embeddings, losses, data)
            for row in scored:
                row["rescore"] = label
            rows.extend(scored)
            print(f"{label} {seed} {family} n={len(embeddings)}", flush=True)
    return pd.DataFrame(rows)


def _refit_stress() -> dict:
    groups = {}
    for seed in SEEDS:
        data = _dataset(seed)
        bundles = {"stress_penalty_0": []}
        for init in range(6):
            embedding, loss = fit_neighbor_stress(
                data["X"], k=K, penalty=0.0, init_seed=seed * 100 + init, negative_seed=seed
            )
            bundles["stress_penalty_0"].append((embedding, loss))
        for penalty in (0.1, 1.0, 5.0):
            family = f"stress_penalty_{penalty:g}"
            bundles[family] = []
            for init in range(2):
                embedding, loss = fit_neighbor_stress(
                    data["X"], k=K, penalty=penalty, init_seed=seed * 100 + init, negative_seed=seed
                )
                bundles[family].append((embedding, loss))
        for k in (8, 30):
            family = f"stress_k{k}"
            bundles[family] = []
            for init in range(2):
                embedding, loss = fit_neighbor_stress(
                    data["X"], k=k, penalty=0.0, init_seed=seed * 100 + init, negative_seed=seed + k
                )
                bundles[family].append((embedding, loss))
        for family, pairs in bundles.items():
            groups[(seed, family)] = ([item[0] for item in pairs], np.array([item[1] for item in pairs], dtype=float))
        print(f"refit stress seed {seed}", flush=True)
    return groups


def _gate_table(frame: pd.DataFrame) -> pd.DataFrame:
    part = frame.loc[frame["family"].isin(ELIGIBLE) & np.isclose(frame["epsilon"], GATE_EPSILON) & frame["on_grid"]]
    rows = []
    for (family, statistic), group in part.groupby(["family", "statistic"]):
        passes = int(group["gate_pass"].sum())
        rows.append(
            {
                "family": family,
                "statistic": statistic,
                "passes": passes,
                "replications": int(len(group)),
                "mean_ap_restricted": float(group["ap_restricted"].mean()),
                "mean_fraction_retained": float(group["fraction_retained"].mean()),
            }
        )
    return pd.DataFrame(rows)


def _paired(corrected: pd.DataFrame) -> pd.DataFrame:
    old = pd.read_csv(OLD / "epsilon_metrics.csv")
    keep = [
        "family",
        "data_seed",
        "epsilon",
        "on_grid",
        "statistic",
        "n_retained",
        "fraction_retained",
        "ap_restricted",
        "ap_unrestricted",
        "ap_observation",
        "ap_selected",
        "gate_pass",
    ]
    left = old[keep].rename(
        columns={
            "n_retained": "n_retained_old",
            "fraction_retained": "fraction_retained_old",
            "ap_restricted": "ap_restricted_old",
            "ap_unrestricted": "ap_unrestricted_old",
            "ap_observation": "ap_observation_old",
            "ap_selected": "ap_selected_old",
            "gate_pass": "gate_pass_old",
        }
    )
    right = corrected[keep].rename(
        columns={
            "n_retained": "n_retained_new",
            "fraction_retained": "fraction_retained_new",
            "ap_restricted": "ap_restricted_new",
            "ap_unrestricted": "ap_unrestricted_new",
            "ap_observation": "ap_observation_new",
            "ap_selected": "ap_selected_new",
            "gate_pass": "gate_pass_new",
        }
    )
    # Entry thresholds are not a stable join key across the two edge definitions.
    merged = left.loc[left["on_grid"]].merge(
        right.loc[right["on_grid"]],
        on=["family", "data_seed", "epsilon", "statistic", "on_grid"],
        how="inner",
    )
    merged["ap_restricted_delta"] = merged["ap_restricted_new"] - merged["ap_restricted_old"]
    return merged


def _plot(paired: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True)
    for axis, family, title in (
        (axes[0], "tsne", "t-SNE, stored embeddings"),
        (axes[1], "stress_penalty_0", "Neighbor stress, stored embeddings"),
    ):
        part = paired.loc[paired["family"].eq(family) & np.isfinite(paired["epsilon"])]
        for statistic, color in (("support", "#0072B2"), ("neg_equation5", "#882255")):
            summary = part.loc[part["statistic"].eq(statistic)].groupby("epsilon")[["ap_restricted_old", "ap_restricted_new"]].mean()
            axis.plot(summary.index, summary["ap_restricted_old"], color=color, ls="--", marker="o", ms=3.5, label=f"{statistic} old")
            axis.plot(summary.index, summary["ap_restricted_new"], color=color, marker="o", ms=3.5, label=f"{statistic} corrected")
        observation = part.groupby("epsilon")[["ap_observation_old", "ap_observation_new"]].mean()
        axis.axhline(observation["ap_observation_old"].iloc[0], color="0.45", ls="--", lw=0.8, label="observation old")
        axis.axhline(observation["ap_observation_new"].iloc[0], color="0.15", ls=":", lw=0.8, label="observation corrected")
        axis.set_xscale("symlog", linthresh=0.001)
        axis.set_ylim(0, 1)
        axis.set_xlabel("Epsilon")
        axis.set_ylabel("Average precision")
        axis.set_title(title)
    axes[1].legend(frameon=False, fontsize=6, loc="lower right")
    figure.savefig(OUT / "epsilon_precision_paired.pdf")
    figure.savefig(OUT / "epsilon_precision_paired.png", dpi=200)
    plt.close(figure)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sensitivity = _sensitivity()
    sensitivity.to_csv(OUT / "graph_shift.csv", index=False)
    stored = _score_groups(_load_stored(), "stored")
    stored.to_csv(OUT / "stored_rescore.csv", index=False)
    paired = _paired(stored)
    paired.to_csv(OUT / "paired_grid.csv", index=False)
    gate = _gate_table(stored)
    gate.to_csv(OUT / "stored_gate.csv", index=False)
    _plot(paired)

    refit = _score_groups(_refit_stress(), "stress_refit")
    refit.to_csv(OUT / "stress_refit.csv", index=False)
    refit_gate = _gate_table(refit)
    refit_gate.to_csv(OUT / "stress_refit_gate.csv", index=False)

    old_controls = pd.read_csv(OLD / "planted_controls.csv")
    new_controls = pd.DataFrame([row for seed in SEEDS for row in planted_controls(seed)])
    new_controls.to_csv(OUT / "planted_controls_corrected.csv", index=False)
    control_pair = old_controls.merge(
        new_controls,
        on=["data_seed", "regime", "statistic"],
        suffixes=("_old", "_new"),
    )
    control_pair["ap_delta"] = control_pair["average_precision_new"] - control_pair["average_precision_old"]
    control_pair.to_csv(OUT / "planted_controls_paired.csv", index=False)

    eligible = paired.loc[paired["family"].isin(ELIGIBLE) & np.isclose(paired["epsilon"], GATE_EPSILON)]
    summary = {
        "stored_gate_passes": int(gate["passes"].sum()),
        "stress_refit_gate_passes": int(refit_gate["passes"].sum()) if len(refit_gate) else 0,
        "stored_eligible_gate_pass_rows": int(eligible["gate_pass_new"].sum()),
        "old_eligible_gate_pass_rows": int(eligible["gate_pass_old"].sum()),
        "mean_graph_shift": sensitivity.groupby(["source", "k"])[["mean_shared_fraction", "mean_pointwise_jaccard"]].mean().reset_index().to_dict(orient="records"),
        "any_restriction_helps_on_stored_grid": bool(
            paired.loc[paired["family"].isin(ELIGIBLE)].apply(lambda row: restriction_helps(row.rename({
                "ap_restricted_new": "ap_restricted",
                "ap_unrestricted_new": "ap_unrestricted",
                "ap_observation_new": "ap_observation",
                "ap_selected_new": "ap_selected",
                "fraction_retained_new": "fraction_retained",
            })), axis=1).any()
        ),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
