"""One table of Checkpoint 17C–17E scores, plus a check of the reported contrasts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from common import CP17C, CP17D, CP17E, WORK, log, write_json

GENERATION = {
    "pacmap": "parametric PaCMAP, PCA alignment, 450 epochs, ANN [100,100,100], ReLU, loss_coeffs [1,1,1], weights {0,0.01,0.05,0.1,0.5,1,5,10}, train seeds {0,1,2}",
    "umap": "parametric CNE, loss_mode umap, adam, 200 epochs, k 15, temperature 0.5, same weight and seed grid",
    "infonce": "parametric CNE, loss_mode infonce, adam, 200 epochs, k 15, temperature 0.5, same weight and seed grid",
}

PROCEDURE = {
    "candidate": "none; the embedding is one trained candidate",
    "comds": "coMDS defaults plus eps 1e-6 and itmax 300; no source weights",
    "locomds_fixed": "single cell tau 0.1, percentile 0.5, itmax 300",
    "locomds_pilot_cell": "single cell copied from the Checkpoint 17C pilot",
    "locomds_tuned": "81-cell adjusted LCMC over tau and percentile; itmax 300",
    "sun_refit": "robust MAD edge score, 10 of 50 neighbors, mean of refit seeds 0, 1, and 2",
    "sun_refit_s0": "Sun refit seed 0",
    "sun_refit_s1": "Sun refit seed 1",
    "sun_refit_s2": "Sun refit seed 2",
    "metaspec_kpca": "manuscript Meta-Spec; kPCA product of one fit",
    "metaspec_umap": "manuscript Meta-Spec; UMAP product of one fit",
    "metaspec": "manuscript Meta-Spec",
    "multisne": "perplexity 30, max_iter 300",
    "procrustes_oneshot": "one alignment to the first view, then the uniform mean",
    "procrustes_gpa": "generalized Procrustes, uniform weights, reflections allowed",
    "averaged_distance_mds": "classical MDS of the mean of mean-normalized distances",
    "distance_mds": "classical MDS of the mean of mean-normalized distances",
    "mean_affinity_spectral": "spectral embedding of the mean k=10 Gaussian affinity",
    "spectral": "spectral embedding of the mean k=10 Gaussian affinity",
    "concat_pca": "concatenate centered unit-RMS views, then two principal components",
    "ambient_graph_refit": "PaCMAP refit on the original 10-neighbor graph",
}


def _family(method: str) -> str:
    name = str(method)
    if name.startswith("sun_refit"):
        return "sun"
    if name.startswith("procrustes"):
        return "procrustes"
    if name.startswith("locomds"):
        return "locomds"
    if name.startswith("metaspec"):
        return "metaspec"
    if name in {"distance_mds", "averaged_distance_mds"}:
        return "distance_mds"
    if name in {"spectral", "mean_affinity_spectral"}:
        return "spectral"
    return name


def _epsilon_fraction(condition: str, n_pool: int, retained: float | None) -> tuple[float | None, float | None]:
    text = str(condition)
    if text in {"unrestricted"}:
        return float("inf"), 1.0
    if text in {"rashomon"}:
        return 0.05, None if retained is None else retained / n_pool
    if text.startswith("eps_"):
        label = text.replace("eps_", "")
        epsilon = float("inf") if label == "infinity" else float(label)
        return epsilon, None if retained is None else retained / n_pool
    if text.startswith("random_"):
        return None, None if retained is None else retained / n_pool
    return None, None


def _subset_sizes() -> dict[tuple, int]:
    sizes = {}
    roots = [
        (CP17E / "epsilon" / "subsets", "epsilon", "swiss", 331),
        (CP17D / "subsets", "cp17d", "swiss", 331),
    ]
    for dataset in ("swiss", "scurve", "gaussian"):
        for seed in (44001, 44002, 44003):
            roots.append((CP17E / "realizations" / f"{dataset}_s{seed}" / "subsets", "realization", dataset, seed))
    for objective in ("umap", "infonce"):
        roots.append((CP17E / "pilot" / objective / "subsets", f"pilot_{objective}", "swiss", 44001))
    for path, block, dataset, seed in roots:
        if not path.is_dir():
            continue
        for member_file in path.glob("*.txt"):
            count = sum(1 for line in member_file.read_text().splitlines() if line.strip())
            sizes[(block, dataset, seed, member_file.stem)] = count
    return sizes


def _from_17e(sizes: dict) -> pd.DataFrame:
    frame = pd.read_csv(CP17E / "evaluation.csv")
    rows = []
    for row in frame.itertuples(index=False):
        block = str(row.block)
        if block == "epsilon":
            role = "cp17e_epsilon_same_archived_pool"
            objective = "pacmap"
            generation_key = "pacmap"
        elif block.startswith("pilot_"):
            role = "cp17e_objective_pilot"
            objective = block.split("_", 1)[1]
            generation_key = objective
        else:
            role = "cp17e_independent"
            objective = "pacmap"
            generation_key = "pacmap"
        dataset = str(row.dataset)
        seed = int(row.data_seed) if pd.notna(row.data_seed) else 331
        condition = str(row.condition)
        retained = sizes.get((block, dataset, seed, condition))
        if retained is None and block == "epsilon":
            retained = sizes.get(("epsilon", "swiss", 331, condition))
        epsilon, fraction = _epsilon_fraction(condition, 24, retained)
        identifier = condition if row.method == "candidate" else ""
        rows.append({
            "source_checkpoint": "17E",
            "evidence_role": role,
            "geometry_unit": f"{dataset}_s{seed}",
            "independent_of_archived_pilot": role == "cp17e_independent",
            "dataset": dataset,
            "data_seed": seed,
            "objective": objective,
            "candidate_generation": GENERATION[generation_key],
            "candidate_identifiers": identifier,
            "native_loss": row.native,
            "weight": row.weight,
            "train_seed": row.train_seed,
            "loss_range": row.loss_range,
            "selection_condition": condition,
            "epsilon": epsilon,
            "n_retained": retained,
            "retained_fraction": fraction,
            "aggregator": row.method,
            "aggregator_family": _family(row.method),
            "hyperparameter_procedure": PROCEDURE.get(str(row.method), "see the checkpoint protocol"),
            "intrinsic_triplet_balanced": row.intrinsic_triplet_balanced,
            "intrinsic_triplet_isometric": row.intrinsic_triplet_isometric,
            "parameter_triplet_accuracy": row.parameter_triplet_accuracy,
            "arc_length_triplet_accuracy": row.arc_length_triplet_accuracy,
            "height_triplet_accuracy": row.height_triplet_accuracy,
            "ambient_trustworthiness": row.ambient_trustworthiness,
            "within_cluster_trustworthiness": row.within_cluster_trustworthiness,
            "seconds": row.seconds,
            "cap_hit": row.cap_hit,
            "converged": row.converged,
            "status": row.status,
        })
    return pd.DataFrame(rows)


def _from_17c() -> pd.DataFrame:
    frame = pd.read_csv(CP17C / "evaluation.csv")
    rows = []
    for row in frame.itertuples(index=False):
        rows.append({
            "source_checkpoint": "17C",
            "evidence_role": "cp17c_exploratory_pilot",
            "geometry_unit": "swiss_s331",
            "independent_of_archived_pilot": False,
            "dataset": "swiss",
            "data_seed": 331,
            "objective": "pacmap",
            "candidate_generation": GENERATION["pacmap"],
            "candidate_identifiers": row.name,
            "native_loss": row.native,
            "weight": row.weight,
            "train_seed": row.seed,
            "loss_range": None,
            "selection_condition": row.group,
            "epsilon": None,
            "n_retained": None,
            "retained_fraction": None,
            "aggregator": "candidate" if row.group == "candidate" else row.group,
            "aggregator_family": "candidate" if row.group == "candidate" else str(row.group),
            "hyperparameter_procedure": "Checkpoint 17C pilot; arc_triplet_accuracy there is parameter t",
            "intrinsic_triplet_balanced": row.intrinsic_triplet_balanced,
            "intrinsic_triplet_isometric": row.intrinsic_triplet_isometric,
            "parameter_triplet_accuracy": row.arc_triplet_accuracy,
            "arc_length_triplet_accuracy": None,
            "height_triplet_accuracy": row.height_triplet_accuracy,
            "ambient_trustworthiness": row.ambient_trustworthiness,
            "within_cluster_trustworthiness": None,
            "seconds": None,
            "cap_hit": None,
            "converged": None,
            "status": "ok",
        })
    return pd.DataFrame(rows)


def _from_17d(sizes: dict) -> pd.DataFrame:
    frame = pd.read_csv(CP17D / "evaluation.csv")
    rows = []
    for row in frame.itertuples(index=False):
        condition = str(row.condition)
        retained = sizes.get(("cp17d", "swiss", 331, condition))
        epsilon, fraction = _epsilon_fraction(condition, 24, retained)
        rows.append({
            "source_checkpoint": "17D",
            "evidence_role": "cp17d_same_archived_pool",
            "geometry_unit": "swiss_s331",
            "independent_of_archived_pilot": False,
            "dataset": "swiss",
            "data_seed": 331,
            "objective": "pacmap",
            "candidate_generation": GENERATION["pacmap"],
            "candidate_identifiers": "",
            "native_loss": None,
            "weight": None,
            "train_seed": None,
            "loss_range": None,
            "selection_condition": condition,
            "epsilon": epsilon,
            "n_retained": retained,
            "retained_fraction": fraction,
            "aggregator": row.method,
            "aggregator_family": _family(row.method),
            "hyperparameter_procedure": PROCEDURE.get(str(row.method), "see Checkpoint 17D"),
            "intrinsic_triplet_balanced": row.intrinsic_triplet_balanced,
            "intrinsic_triplet_isometric": row.intrinsic_triplet_isometric,
            "parameter_triplet_accuracy": row.arc_triplet_accuracy,
            "arc_length_triplet_accuracy": None,
            "height_triplet_accuracy": row.height_triplet_accuracy,
            "ambient_trustworthiness": row.ambient_trustworthiness,
            "within_cluster_trustworthiness": None,
            "seconds": None,
            "cap_hit": None,
            "converged": None if row.status != "ok" else True,
            "status": row.status,
        })
    return pd.DataFrame(rows)


def _value(frame: pd.DataFrame, method: str, condition: str, dataset: str, seed: int, block: str) -> float:
    hit = frame[
        frame.block.eq(block)
        & frame.method.eq(method)
        & frame.condition.eq(condition)
        & frame.dataset.eq(dataset)
        & frame.data_seed.eq(seed)
    ]
    if hit.empty:
        return float("nan")
    return float(hit.iloc[0].intrinsic_triplet_balanced)


def verify() -> dict:
    frame = pd.read_csv(CP17E / "evaluation.csv")
    report = {"metaspec_umap_versus_individuals": {}, "comds_archived_eps_0.05": None, "swiss_comds_restriction": []}
    archived = frame[(frame.block == "epsilon") & (frame.method == "comds") & (frame.condition == "eps_0.05")]
    report["comds_archived_eps_0.05"] = float(archived.iloc[0].intrinsic_triplet_balanced)
    for seed in (44001, 44002, 44003):
        full = _value(frame, "comds", "unrestricted", "swiss", seed, "realization")
        restricted = _value(frame, "comds", "rashomon", "swiss", seed, "realization")
        report["swiss_comds_restriction"].append({
            "seed": seed,
            "restricted_minus_unrestricted": restricted - full,
            "restricted": restricted,
            "unrestricted": full,
        })
    for block in ("pilot_umap", "pilot_infonce"):
        candidates = frame[(frame.block == block) & (frame.method == "candidate")].copy()
        lowest = candidates.loc[candidates.native.idxmin()]
        trusted = candidates.loc[candidates.ambient_trustworthiness.idxmax()]
        oracle = candidates.loc[candidates.intrinsic_triplet_balanced.idxmax()]
        entry = {}
        for condition in ("unrestricted", "rashomon"):
            score = float(frame[(frame.block == block) & (frame.method == "metaspec_umap") & (frame.condition == condition)].iloc[0].intrinsic_triplet_balanced)
            entry[condition] = {
                "metaspec_umap": score,
                "above_lowest_native": score > float(lowest.intrinsic_triplet_balanced),
                "above_highest_trust": score > float(trusted.intrinsic_triplet_balanced),
                "above_oracle_individual": score > float(oracle.intrinsic_triplet_balanced),
                "lowest_native_file": str(lowest.condition),
                "lowest_native_balanced": float(lowest.intrinsic_triplet_balanced),
                "highest_trust_file": str(trusted.condition),
                "highest_trust_balanced": float(trusted.intrinsic_triplet_balanced),
                "oracle_file": str(oracle.condition),
                "oracle_balanced": float(oracle.intrinsic_triplet_balanced),
            }
        report["metaspec_umap_versus_individuals"][block] = entry
    return report


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    sizes = _subset_sizes()
    table = pd.concat([_from_17c(), _from_17d(sizes), _from_17e(sizes)], ignore_index=True)
    table.to_csv(WORK / "unified_results.csv", index=False)
    checked = verify()
    write_json(WORK / "verification.json", checked)
    log(
        "unified rows "
        f"{len(table)}; archived CoMDS eps 0.05 = {checked['comds_archived_eps_0.05']}"
    )
    print(json.dumps(checked, indent=2))


if __name__ == "__main__":
    main()
