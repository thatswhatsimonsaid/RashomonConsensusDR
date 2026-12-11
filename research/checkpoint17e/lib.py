"""Shared paths, membership, and content hashes for Checkpoint 17E.

A cache hit copies a finished fit. It does not recompute one.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path("/agent/repos/RashomonConsensusDR")
HERE = ROOT / "research" / "checkpoint17e"
WORK = HERE / "work"
CP17C = ROOT / "research" / "checkpoint17c" / "work"
CP17D = ROOT / "research" / "checkpoint17d" / "work"
PYTHON = "/home/ubuntu/rashomon-venv/bin/python"
WEIGHTS = [0, 0.01, 0.05, 0.1, 0.5, 1, 5, 10]
TRAIN_SEEDS = [0, 1, 2]
DATA_SEEDS = [44001, 44002, 44003]
DATASETS = ["swiss", "scurve", "gaussian"]
EPSILONS = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, float("inf")]
PYTHON_METHODS = [
    "procrustes_oneshot",
    "procrustes_gpa",
    "averaged_distance_mds",
    "mean_affinity_spectral",
    "concat_pca",
]
R_METHODS = ["comds", "locomds_fixed", "metaspec", "multisne"]
TUNED = "locomds_tuned"
SUN = "sun_refit"
CHEAP_METHODS = PYTHON_METHODS + R_METHODS + [SUN]
PRIMARY_MANIFOLD = "intrinsic_triplet_balanced"
PRIMARY_GAUSSIAN = "within_cluster_trustworthiness"


def weight_token(weight: float) -> str:
    return format(weight, ".10g")


def candidate_name(weight: float, seed: int) -> str:
    return f"{weight_token(weight)}_0.9_{seed}.npy"


def epsilon_label(epsilon: float) -> str:
    if epsilon == float("inf"):
        return "infinity"
    return format(epsilon, ".10g")


def multiplicative(loss: float, minimum: float, epsilon: float) -> bool:
    if epsilon == float("inf"):
        return True
    return float(loss) <= float(minimum) + float(epsilon) * max(abs(float(minimum)), 1e-8)


def read_names(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def write_names(path: Path, names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(names) + "\n")


def load_embedding(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path).astype(np.float64)
    return np.loadtxt(path, delimiter=",").astype(np.float64)


def member_digest(method: str, names: list[str], embedding_dir: Path, extra: str = "") -> str:
    digest = hashlib.sha256()
    digest.update(method.encode())
    digest.update(b"\0")
    digest.update(extra.encode())
    digest.update(b"\0")
    for name in names:
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update((embedding_dir / name).read_bytes())
    return digest.hexdigest()


def copy_tree_files(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.is_file():
            shutil.copy2(path, destination / path.name)


def cache_hit(work: Path, digest: str, destination: Path) -> bool:
    source = work / "cache" / digest
    marker = source / "COMPLETE"
    if not marker.exists():
        return False
    copy_tree_files(source, destination)
    record_path = destination / "record.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    record["cache_hit"] = True
    record["digest"] = digest
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    return True


def store_cache(work: Path, digest: str, destination: Path) -> None:
    target = work / "cache" / digest
    if (target / "COMPLETE").exists():
        return
    target.mkdir(parents=True, exist_ok=True)
    copy_tree_files(destination, target)
    (target / "COMPLETE").write_text(digest + "\n")


def finished(destination: Path) -> bool:
    names = ("NOT_APPLICABLE", "embedding.npy", "embedding.csv", "seed_0.npy", "kpca.csv")
    return any((destination / name).exists() for name in names)


def mean_off_diagonal(matrix: np.ndarray) -> float:
    upper = matrix[np.triu_indices(len(matrix), 1)]
    return float(upper.mean()) if len(upper) else float("nan")
