"""Exploratory pool of PaCMAP and UMAP on the shared Swiss roll. Not a new method."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    CP17E,
    HERE,
    WORK,
    assert_protocol_committed,
    context_for,
    finished_embedding,
    load_embedding,
    log,
    run_r,
    save_embedding,
    score_file,
    write_json,
)
from python_aggregators import (
    averaged_distance_mds,
    concat_pca,
    mean_affinity_spectral,
    procrustes_gpa,
    procrustes_oneshot,
)
from weighted import (
    averaged_distance_mds_weighted,
    mean_affinity_spectral_weighted,
    procrustes_gpa_weighted,
    procrustes_oneshot_weighted,
)

UNIFORM = {
    "procrustes_oneshot": procrustes_oneshot,
    "procrustes_gpa": procrustes_gpa,
    "averaged_distance_mds": averaged_distance_mds,
    "mean_affinity_spectral": mean_affinity_spectral,
    "concat_pca": concat_pca,
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def objective_paths() -> dict[str, Path]:
    return {
        "pacmap": CP17E / "realizations" / "swiss_s44001",
        "umap": CP17E / "pilot" / "umap",
        "infonce": CP17E / "pilot" / "infonce",
    }


def stage(objectives: list[str], destination: Path) -> pd.DataFrame:
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for objective in objectives:
        source = objective_paths()[objective]
        losses = pd.read_csv(source / "candidate_losses.csv")
        rashomon = set((source / "subsets" / "rashomon.txt").read_text().split())
        for row in losses.itertuples(index=False):
            name = f"{objective}__{row.file}"
            npy = destination / name
            csv = destination / f"{objective}__{Path(row.file).stem}.csv"
            if not npy.exists():
                shutil.copy2(source / "embeddings" / row.file, npy)
            if not csv.exists():
                shutil.copy2(source / "embeddings" / Path(row.file).with_suffix(".csv"), csv)
            rows.append({
                "staged": name,
                "objective": objective,
                "file": row.file,
                "native": float(row.native),
                "weight": float(row.weight),
                "seed": int(row.seed),
                "in_rashomon": row.file in rashomon,
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(destination / "manifest.csv", index=False)
    return frame


def weights_for(frame: pd.DataFrame, balanced: bool) -> np.ndarray:
    if not balanced:
        return np.ones(len(frame))
    counts = Counter(frame.objective)
    return np.array([1.0 / counts[objective] for objective in frame.objective])


def fit_uniform(name: str, views: list[np.ndarray], destination: Path) -> None:
    if finished_embedding(destination):
        return
    started = time.perf_counter()
    if len(views) == 1:
        embedding, info = views[0], {"method_applied": "identity"}
    else:
        embedding, info = UNIFORM[name](views)
    info.update({"seconds": time.perf_counter() - started, "weighting": "uniform", "converged": bool(info.get("converged", True)), "cap_hit": False})
    save_embedding(destination, embedding, info)


def fit_balanced(name: str, views: list[np.ndarray], weights: np.ndarray, destination: Path) -> None:
    if finished_embedding(destination):
        return
    functions = {
        "procrustes_oneshot": procrustes_oneshot_weighted,
        "procrustes_gpa": procrustes_gpa_weighted,
        "averaged_distance_mds": averaged_distance_mds_weighted,
        "mean_affinity_spectral": mean_affinity_spectral_weighted,
    }
    started = time.perf_counter()
    embedding, info = functions[name](views, weights)
    info["seconds"] = time.perf_counter() - started
    info["weighting"] = "objective_balanced"
    save_embedding(destination, embedding, info)


def fit_comds(members: list[str], embedding_dir: Path, x_csv: Path, destination: Path, weight_file: Path | None) -> None:
    if (destination / "embedding.csv").exists() or (destination / "embedding.npy").exists():
        return
    destination.mkdir(parents=True, exist_ok=True)
    member_file = destination / "members.txt"
    member_file.write_text("\n".join(members) + "\n")
    if weight_file is None:
        run_r(HERE.parent / "checkpoint17e" / "run_r.R", [
            "comds", str(member_file), str(embedding_dir), str(x_csv), str(destination), "44001",
        ])
    else:
        run_r(HERE / "run_comds_weights.R", [
            str(member_file), str(embedding_dir), str(x_csv), str(destination), str(weight_file),
        ])
    if (destination / "embedding.csv").exists() and not (destination / "embedding.npy").exists():
        np.save(destination / "embedding.npy", np.loadtxt(destination / "embedding.csv", delimiter=","))


def main() -> None:
    assert_protocol_committed()
    paths = objective_paths()
    x_hashes = {name: digest(path / "X.csv") for name, path in paths.items()}
    triplet_hashes = {name: digest(path / "triplets.npy") for name, path in paths.items()}
    if len(set(x_hashes.values())) != 1 or len(set(triplet_hashes.values())) != 1:
        raise RuntimeError(f"observation files disagree: {x_hashes} {triplet_hashes}")
    stability_path = WORK / "infonce_stability.json"
    stable = False
    if stability_path.exists():
        stable = bool(json.loads(stability_path.read_text())["stable_for_loss_restriction"])
    objectives = ["pacmap", "umap"] + (["infonce"] if stable else [])
    notes = {
        "x_sha256": x_hashes["pacmap"],
        "triplets_sha256": triplet_hashes["pacmap"],
        "objectives": objectives,
        "infonce_in_primary_pool": stable,
        "omitted": [
            "Meta-Spec, Sun, and Multi-SNE have no source-weight argument in the drivers used here.",
            "Concatenation PCA is uniform only.",
            "InfoNCE is outside the primary pool when membership is unresolved.",
        ],
    }
    write_json(WORK / "hetero_notes.json", notes)
    root = WORK / "hetero"
    manifest = stage(objectives, root / "embeddings")
    evaluation = pd.read_csv(CP17E / "evaluation.csv")
    selected = []
    for objective in objectives:
        block = "realization" if objective == "pacmap" else f"pilot_{objective}"
        rows = evaluation[
            (evaluation.block == block)
            & (evaluation.method == "candidate")
            & (evaluation.dataset == "swiss")
            & (evaluation.data_seed == 44001)
        ]
        lowest = rows.loc[rows.native.idxmin()]
        trusted = rows.loc[rows.ambient_trustworthiness.idxmax()]
        selected.append({"role": "lowest_native", "objective": objective, "file": f"{objective}__{lowest.condition}", "balanced": float(lowest.intrinsic_triplet_balanced), "trust": float(lowest.ambient_trustworthiness)})
        selected.append({"role": "highest_trust", "objective": objective, "file": f"{objective}__{trusted.condition}", "balanced": float(trusted.intrinsic_triplet_balanced), "trust": float(trusted.ambient_trustworthiness)})
    pd.DataFrame(selected).to_csv(root / "selectors.csv", index=False)
    groups = {
        "A_all_uniform": (manifest, False),
        "B_restricted_uniform": (manifest[manifest.in_rashomon], False),
        "C_all_balanced": (manifest, True),
        "D_restricted_balanced": (manifest[manifest.in_rashomon], True),
        "E_lowest_native": (manifest[manifest.staged.isin([row["file"] for row in selected if row["role"] == "lowest_native"])], False),
        "Etrust_highest_trust": (manifest[manifest.staged.isin([row["file"] for row in selected if row["role"] == "highest_trust"])], False),
    }
    x_csv = paths["pacmap"] / "X.csv"
    context = context_for({
        "context_dir": paths["pacmap"],
        "dataset": "swiss",
        "triplets": paths["pacmap"] / "triplets.npy",
    })
    scored = []
    for condition, (members, balanced) in groups.items():
        members = members.reset_index(drop=True)
        names = members.staged.tolist()
        views = [load_embedding(root / "embeddings" / name) for name in names]
        weight = weights_for(members, balanced)
        weight_path = root / condition / "weights.txt"
        weight_path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(weight_path, weight)
        (root / condition / "members.txt").write_text("\n".join(names) + "\n")
        method_names = list(UNIFORM) if not balanced else [
            "procrustes_oneshot", "procrustes_gpa", "averaged_distance_mds", "mean_affinity_spectral",
        ]
        for method in method_names:
            destination = root / condition / method
            if balanced:
                fit_balanced(method, views, weight, destination)
            else:
                fit_uniform(method, views, destination)
            scores = score_file(destination / "embedding.npy", context, 44001)
            scored.append({"condition": condition, "method": method, "weighting": "objective_balanced" if balanced else "uniform", "n_members": len(names), "status": "ok", "exploratory": True, **scores})
        if not balanced or True:
            destination = root / condition / "comds"
            fit_comds(names, root / "embeddings", x_csv, destination, weight_path if balanced else None)
            scores = score_file(destination / "embedding.npy", context, 44001)
            scored.append({"condition": condition, "method": "comds", "weighting": "objective_balanced" if balanced else "uniform", "n_members": len(names), "status": "ok", "exploratory": True, **scores})
        if balanced:
            scored.append({"condition": condition, "method": "concat_pca", "weighting": "objective_balanced", "status": "not_applicable", "exploratory": True, "n_members": len(names)})
        log(f"hetero {condition} n={len(names)} balanced={balanced}")
        pd.DataFrame(scored).to_csv(WORK / "hetero_scores.csv", index=False)
    log(f"hetero rows {len(scored)} objectives {objectives}")


if __name__ == "__main__":
    main()
