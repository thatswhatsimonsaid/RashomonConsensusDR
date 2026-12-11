"""Run the deterministic Python aggregators on every subset."""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path("/agent/repos/RashomonConsensusDR")
sys.path.insert(0, str(ROOT / "redr"))
sys.path.insert(0, str(ROOT / "research" / "checkpoint17d"))

from python_aggregators import (  # noqa: E402
    averaged_distance_mds,
    concat_pca,
    mean_affinity_spectral,
    procrustes_gpa,
    procrustes_oneshot,
)

HERE = ROOT / "research" / "checkpoint17d"
POOL = ROOT / "research" / "checkpoint17c" / "work" / "embeddings" / "swiss400" / "pacmap" / "pca"
METHODS = {
    "procrustes_oneshot": procrustes_oneshot,
    "procrustes_gpa": procrustes_gpa,
    "distance_mds": averaged_distance_mds,
    "spectral": mean_affinity_spectral,
    "concat_pca": concat_pca,
}


def members(name: str) -> list[str]:
    return [line.strip() for line in (HERE / "work" / "subsets" / f"{name}.txt").read_text().splitlines() if line.strip()]


def load(names: list[str]) -> list[np.ndarray]:
    return [np.load(POOL / name).astype(np.float64) for name in names]


def peak_memory_kb() -> int | None:
    status = Path("/proc/self/status").read_text().splitlines()
    for line in status:
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    return None


def main() -> None:
    subset_names = ["unrestricted", "rashomon", "cutoff"] + [f"random_{index:02d}" for index in range(10)]
    log_path = HERE / "work" / "python_log.jsonl"
    for subset in subset_names:
        views = load(members(subset))
        for method, function in METHODS.items():
            destination = HERE / "work" / "outputs" / method / subset
            if (destination / "embedding.npy").exists():
                print(f"exists {method} {subset}", flush=True)
                continue
            destination.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            try:
                embedding, info = function(views)
                seconds = time.perf_counter() - started
                np.save(destination / "embedding.npy", np.asarray(embedding, dtype=np.float64))
                record = {
                    "method": method,
                    "subset": subset,
                    "status": "ok",
                    "seconds": seconds,
                    "peak_memory_kb": peak_memory_kb(),
                    "info": info,
                }
            except Exception as exc:
                seconds = time.perf_counter() - started
                record = {
                    "method": method,
                    "subset": subset,
                    "status": "failed",
                    "seconds": seconds,
                    "peak_memory_kb": peak_memory_kb(),
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
                (destination / "FAILED.txt").write_text(record["traceback"])
            (destination / "record.json").write_text(json.dumps(record, indent=2) + "\n")
            with log_path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(method, subset, record["status"], round(record["seconds"], 3), flush=True)


if __name__ == "__main__":
    main()
