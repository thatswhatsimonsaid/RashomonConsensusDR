"""Shared paths and scoring for Checkpoint 17F. No new candidate training."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/agent/repos/RashomonConsensusDR")
HERE = ROOT / "research" / "checkpoint17f"
WORK = HERE / "work"
CP17C = ROOT / "research" / "checkpoint17c" / "work"
CP17D = ROOT / "research" / "checkpoint17d" / "work"
CP17E_CODE = ROOT / "research" / "checkpoint17e"
CP17E = CP17E_CODE / "work"
PYTHON = "/home/ubuntu/rashomon-venv/bin/python"
PROTOCOL = HERE / "protocol.json"

sys.path.insert(0, str(ROOT / "research" / "checkpoint17d"))
sys.path.insert(0, str(ROOT / "redr"))
sys.path.insert(0, str(CP17E_CODE))

from evaluate import load_context, score_embedding  # noqa: E402
from lib import load_embedding, mean_off_diagonal, read_names  # noqa: E402
from python_aggregators import (  # noqa: E402
    averaged_distance_mds,
    concat_pca,
    mean_affinity_spectral,
    procrustes_gpa,
    procrustes_oneshot,
)
from redr.diversity import (  # noqa: E402
    pairwise_distance_disagreement,
    pairwise_neighborhood_overlap,
    pairwise_procrustes,
)

ENV = os.environ.copy()
ENV["R_LIBS_USER"] = "/home/ubuntu/R/library"
ENV["RENV_CONFIG_AUTOLOADER_ENABLED"] = "false"
ENV["OMP_NUM_THREADS"] = "1"
ENV["PYTHONPATH"] = str(ROOT / "redr")

PYTHON_METHODS = {
    "procrustes_oneshot": procrustes_oneshot,
    "procrustes_gpa": procrustes_gpa,
    "averaged_distance_mds": averaged_distance_mds,
    "mean_affinity_spectral": mean_affinity_spectral,
    "concat_pca": concat_pca,
}

PRIMARY = "intrinsic_triplet_balanced"


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {message}"
    print(line, flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "orchestrate.log").open("a") as handle:
        handle.write(line + "\n")


def assert_protocol_committed() -> None:
    recorded = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", "research/CHECKPOINT_17F_PROTOCOL.md"],
        cwd=ROOT,
        text=True,
    ).strip()
    if not recorded:
        raise RuntimeError("the protocol is not committed")
    blob = subprocess.check_output(
        ["git", "rev-parse", "HEAD:research/CHECKPOINT_17F_PROTOCOL.md"],
        cwd=ROOT,
        text=True,
    ).strip()
    worktree = subprocess.check_output(
        ["git", "hash-object", "research/CHECKPOINT_17F_PROTOCOL.md"],
        cwd=ROOT,
        text=True,
    ).strip()
    if blob != worktree:
        raise RuntimeError("the working protocol differs from the committed protocol")


def pools() -> list[dict]:
    rows = []
    archived = {
        "pool": "archived_swiss",
        "dataset": "swiss",
        "data_seed": 331,
        "objective": "pacmap",
        "role": "cp17c_pilot",
        "embedding_dir": CP17C / "embeddings" / "swiss400" / "pacmap" / "pca",
        "losses": CP17C / "candidate_losses.csv",
        "context_dir": CP17E / "epsilon" / "sample",
        "triplets": CP17C / "evaluation_triplets.npy",
        "x_csv": CP17C / "X.csv",
        "saved_roots": [CP17E / "epsilon" / "outputs", CP17D / "outputs"],
        "pair_neighbors": CP17C / "generated_pairs" / "swiss400_pair_neighbors_2.npy",
        "block": "epsilon",
    }
    rows.append(archived)
    for dataset in ("swiss", "scurve"):
        for seed in (44001, 44002, 44003):
            work = CP17E / "realizations" / f"{dataset}_s{seed}"
            rows.append({
                "pool": f"{dataset}_s{seed}",
                "dataset": dataset,
                "data_seed": seed,
                "objective": "pacmap",
                "role": "cp17e_independent",
                "embedding_dir": work / "embeddings",
                "losses": work / "candidate_losses.csv",
                "context_dir": work,
                "triplets": work / "triplets.npy",
                "x_csv": work / "X.csv",
                "saved_roots": [work / "outputs"],
                "pair_neighbors": work / "generated_pairs" / "pair_neighbors_2.npy",
                "block": "realization",
            })
    return rows


def context_for(pool: dict) -> dict:
    return load_context(pool["context_dir"], pool["dataset"], pool["triplets"])


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None:
        return None
    return value


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(payload), indent=2) + "\n")


def save_embedding(path: Path, embedding: np.ndarray, record: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    array = np.asarray(embedding, dtype=np.float64)
    np.save(path / "embedding.npy", array)
    np.savetxt(path / "embedding.csv", array, delimiter=",")
    write_json(path / "record.json", record)


def finished_embedding(path: Path) -> bool:
    return (path / "embedding.npy").exists() or (path / "NOT_APPLICABLE").exists()


def locate_saved(pool: dict, method: str, names: list[str]) -> Path | None:
    wanted = set(names)
    folder = {"metaspec": "metaspec", "sun_refit": "sun_refit"}.get(method, method)
    aliases = {
        "averaged_distance_mds": ["averaged_distance_mds", "distance_mds"],
        "mean_affinity_spectral": ["mean_affinity_spectral", "spectral"],
    }
    folders = aliases.get(method, [folder])
    for root in pool["saved_roots"]:
        for name in folders:
            method_dir = Path(root) / name
            if not method_dir.is_dir():
                continue
            for condition in method_dir.iterdir():
                members = condition / "members.txt"
                if not members.exists():
                    sibling = method_dir.parent.parent / "subsets" / f"{condition.name}.txt"
                    members = sibling if sibling.exists() else members
                if not members.exists():
                    continue
                if set(read_names(members)) != wanted:
                    continue
                if method == "sun_refit" and (condition / "seed_0.npy").exists():
                    return condition
                if method == "metaspec" and (condition / "kpca.csv").exists():
                    return condition
                if (condition / "embedding.npy").exists() or (condition / "embedding.csv").exists():
                    return condition
    return None


def copy_saved(source: Path, destination: Path, method: str) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    if method == "metaspec":
        for name in ("kpca.csv", "umap.csv", "record.txt", "record.json"):
            if (source / name).exists():
                (destination / name).write_bytes((source / name).read_bytes())
        return
    if method == "sun_refit":
        for path in source.iterdir():
            if path.is_file():
                (destination / path.name).write_bytes(path.read_bytes())
        return
    if (source / "embedding.npy").exists():
        embedding = np.load(source / "embedding.npy")
    else:
        embedding = np.loadtxt(source / "embedding.csv", delimiter=",")
    record = {"reused_from": str(source), "method_applied": method}
    if (source / "record.json").exists():
        record.update(json.loads((source / "record.json").read_text()))
        record["reused_from"] = str(source)
    elif (source / "record.txt").exists():
        record["record_txt"] = (source / "record.txt").read_text()
    save_embedding(destination, embedding, record)


def fit_python(method: str, views: list[np.ndarray]) -> tuple[np.ndarray, dict]:
    if len(views) == 1:
        return views[0], {"method_applied": "identity", "converged": True, "cap_hit": False}
    embedding, info = PYTHON_METHODS[method](views)
    info = {"method_applied": method, "cap_hit": False, **info}
    info["converged"] = bool(info.get("converged", True))
    return np.asarray(embedding, dtype=np.float64), info


def run_r(script: Path, args: list[str]) -> None:
    command = ["Rscript", str(script), *args]
    completed = subprocess.run(command, env=ENV, cwd=ROOT, text=True, capture_output=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr[-2000:] or completed.stdout[-2000:])


def score_file(path: Path, context: dict, data_seed: int) -> dict:
    if path.suffix == ".npy":
        embedding = np.load(path)
    else:
        embedding = np.loadtxt(path, delimiter=",")
    return score_embedding(embedding, context, data_seed)


def diversity_of(views: list[np.ndarray]) -> dict:
    if len(views) < 2:
        return {
            "pairwise_procrustes": float("nan"),
            "neighborhood_overlap": float("nan"),
            "pairwise_distance_disagreement": float("nan"),
        }
    return {
        "pairwise_procrustes": mean_off_diagonal(pairwise_procrustes(views)),
        "neighborhood_overlap": mean_off_diagonal(pairwise_neighborhood_overlap(views, k=10)),
        "pairwise_distance_disagreement": mean_off_diagonal(pairwise_distance_disagreement(views)),
    }
