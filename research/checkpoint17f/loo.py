"""Leave-one-out and single additions on the two S-curve realizations.

locomds_held_fixed uses tau 0.001 and percentile 0.6. It is not a retune.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    CP17E,
    CP17E_CODE,
    HERE,
    PRIMARY,
    PYTHON_METHODS,
    WORK,
    assert_protocol_committed,
    context_for,
    copy_saved,
    finished_embedding,
    fit_python,
    load_embedding,
    locate_saved,
    log,
    pools,
    read_names,
    run_r,
    save_embedding,
    score_file,
)
from redr.diversity import pairwise_neighborhood_overlap

LOO_POOLS = ("scurve_s44001", "scurve_s44002")
METHODS = [
    "procrustes_gpa",
    "procrustes_oneshot",
    "averaged_distance_mds",
    "concat_pca",
    "mean_affinity_spectral",
    "comds",
]


def pool_by_name(name: str) -> dict:
    return next(pool for pool in pools() if pool["pool"] == name)


def slug(name: str) -> str:
    return name.replace(".npy", "")


def fit_members(pool: dict, destination: Path, method: str, names: list[str]) -> None:
    if finished_embedding(destination):
        return
    saved = locate_saved(pool, method, names)
    if saved is not None:
        copy_saved(saved, destination, method)
        return
    destination.mkdir(parents=True, exist_ok=True)
    (destination.parent / "members.txt").write_text("\n".join(names) + "\n")
    if method in PYTHON_METHODS:
        views = [load_embedding(pool["embedding_dir"] / name) for name in names]
        started = time.perf_counter()
        embedding, info = fit_python(method, views)
        info["seconds"] = time.perf_counter() - started
        info["n_members"] = len(names)
        save_embedding(destination, embedding, info)
        return
    if method == "comds":
        members = destination.parent / "members.txt"
        run_r(CP17E_CODE / "run_r.R", [
            "comds", str(members), str(pool["embedding_dir"]), str(pool["x_csv"]), str(destination), str(pool["data_seed"]),
        ])
        return
    if method == "locomds_held_fixed":
        members = destination.parent / "members.txt"
        run_r(HERE / "run_held_fixed.R", [
            str(members), str(pool["embedding_dir"]), str(pool["x_csv"]), str(destination),
        ])
        csv_path = destination / "embedding.csv"
        if csv_path.exists() and not (destination / "embedding.npy").exists():
            embedding = np.loadtxt(csv_path, delimiter=",")
            np.save(destination / "embedding.npy", embedding)


def score_dir(path: Path, context: dict, data_seed: int) -> dict:
    if (path / "embedding.npy").exists():
        return score_file(path / "embedding.npy", context, data_seed)
    if (path / "embedding.csv").exists():
        return score_file(path / "embedding.csv", context, data_seed)
    raise FileNotFoundError(path)


def main() -> None:
    assert_protocol_committed()
    evaluation = pd.read_csv(CP17E / "evaluation.csv")
    contribution = []
    for pool_name in LOO_POOLS:
        pool = pool_by_name(pool_name)
        context = context_for(pool)
        work = pool["context_dir"]
        full = read_names(work / "subsets" / "unrestricted.txt")
        rashomon = read_names(work / "subsets" / "rashomon.txt")
        views = {name: load_embedding(pool["embedding_dir"] / name) for name in full}
        overlap = pairwise_neighborhood_overlap(list(views.values()), k=10)
        name_index = {name: index for index, name in enumerate(full)}
        candidates = evaluation[
            (evaluation.block == "realization")
            & (evaluation.dataset == pool["dataset"])
            & (evaluation.data_seed == pool["data_seed"])
            & (evaluation.method == "candidate")
        ].set_index("condition")
        root = WORK / "loo" / pool_name
        for method in METHODS:
            fit_members(pool, root / "full" / method, method, full)
            fit_members(pool, root / "rashomon" / method, method, rashomon)
        if pool_name == "scurve_s44001":
            fit_members(pool, root / "full" / "locomds_held_fixed", "locomds_held_fixed", full)
        full_scores = {}
        rashomon_scores = {}
        for method in METHODS:
            full_scores[method] = score_dir(root / "full" / method, context, pool["data_seed"])
            rashomon_scores[method] = score_dir(root / "rashomon" / method, context, pool["data_seed"])
        held_full = None
        if pool_name == "scurve_s44001":
            held_full = score_dir(root / "full" / "locomds_held_fixed", context, pool["data_seed"])
        for name in full:
            others = [item for item in full if item != name]
            for method in METHODS:
                destination = root / "exclude" / slug(name) / method
                fit_members(pool, destination, method, others)
                excluded = score_dir(destination, context, pool["data_seed"])
                if name not in rashomon:
                    added_dir = root / "add" / slug(name) / method
                    fit_members(pool, added_dir, method, rashomon + [name])
                    added = score_dir(added_dir, context, pool["data_seed"])
                    addition_delta = added[PRIMARY] - rashomon_scores[method][PRIMARY]
                    addition_status = "fit"
                else:
                    added = rashomon_scores[method]
                    addition_delta = 0.0
                    addition_status = "already_in_rashomon"
                row = candidates.loc[name]
                others_index = [name_index[item] for item in others]
                contribution.append({
                    "pool": pool_name,
                    "candidate": name,
                    "method": method,
                    "procedure": "membership_refit",
                    "native_loss": float(row.native),
                    "native_rank": int(candidates.native.rank(method="min").loc[name]),
                    "weight": float(row.weight),
                    "train_seed": int(row.train_seed),
                    "in_rashomon": name in rashomon,
                    "individual_balanced": float(row.intrinsic_triplet_balanced),
                    "individual_arc": float(row.arc_length_triplet_accuracy),
                    "individual_height": float(row.height_triplet_accuracy),
                    "individual_trust": float(row.ambient_trustworthiness),
                    "mean_neighborhood_overlap_with_others": float(overlap[name_index[name], others_index].mean()),
                    "full_balanced": full_scores[method][PRIMARY],
                    "loo_balanced": excluded[PRIMARY],
                    "loo_delta": excluded[PRIMARY] - full_scores[method][PRIMARY],
                    "loo_arc_delta": excluded["arc_length_triplet_accuracy"] - full_scores[method]["arc_length_triplet_accuracy"],
                    "loo_height_delta": excluded["height_triplet_accuracy"] - full_scores[method]["height_triplet_accuracy"],
                    "rashomon_balanced": rashomon_scores[method][PRIMARY],
                    "addition_balanced": added[PRIMARY],
                    "addition_delta": addition_delta,
                    "addition_status": addition_status,
                    "exploratory": True,
                })
            if pool_name == "scurve_s44001":
                destination = root / "exclude" / slug(name) / "locomds_held_fixed"
                fit_members(pool, destination, "locomds_held_fixed", others)
                excluded = score_dir(destination, context, pool["data_seed"])
                row = candidates.loc[name]
                contribution.append({
                    "pool": pool_name,
                    "candidate": name,
                    "method": "locomds_held_fixed",
                    "procedure": "held_fixed_tau_0.001_percentile_0.6",
                    "native_loss": float(row.native),
                    "native_rank": int(candidates.native.rank(method="min").loc[name]),
                    "weight": float(row.weight),
                    "train_seed": int(row.train_seed),
                    "in_rashomon": name in rashomon,
                    "individual_balanced": float(row.intrinsic_triplet_balanced),
                    "individual_arc": float(row.arc_length_triplet_accuracy),
                    "individual_height": float(row.height_triplet_accuracy),
                    "individual_trust": float(row.ambient_trustworthiness),
                    "mean_neighborhood_overlap_with_others": float(overlap[name_index[name], [name_index[item] for item in others]].mean()),
                    "full_balanced": held_full[PRIMARY],
                    "loo_balanced": excluded[PRIMARY],
                    "loo_delta": excluded[PRIMARY] - held_full[PRIMARY],
                    "loo_arc_delta": excluded["arc_length_triplet_accuracy"] - held_full["arc_length_triplet_accuracy"],
                    "loo_height_delta": excluded["height_triplet_accuracy"] - held_full["height_triplet_accuracy"],
                    "rashomon_balanced": None,
                    "addition_balanced": None,
                    "addition_delta": None,
                    "addition_status": "not_run",
                    "exploratory": True,
                    "retuned": False,
                })
            log(f"loo {pool_name} {name}")
            pd.DataFrame(contribution).to_csv(WORK / "candidate_contributions.csv", index=False)
    log(f"loo rows {len(contribution)}")


if __name__ == "__main__":
    main()
