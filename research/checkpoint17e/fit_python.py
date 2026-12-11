"""Run one embedding-only Python aggregator, or return the single member."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/agent/repos/RashomonConsensusDR/redr")
sys.path.insert(0, "/agent/repos/RashomonConsensusDR/research/checkpoint17d")

from python_aggregators import (  # noqa: E402
    averaged_distance_mds,
    concat_pca,
    mean_affinity_spectral,
    procrustes_gpa,
    procrustes_oneshot,
)

from lib import load_embedding  # noqa: E402

FUNCTIONS = {
    "procrustes_oneshot": procrustes_oneshot,
    "procrustes_gpa": procrustes_gpa,
    "averaged_distance_mds": averaged_distance_mds,
    "mean_affinity_spectral": mean_affinity_spectral,
    "concat_pca": concat_pca,
}


def write_record(out: Path, payload: dict) -> None:
    (out / "record.json").write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=sorted(FUNCTIONS))
    parser.add_argument("--members", type=Path, required=True)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "embedding.npy").exists():
        print(f"exists {args.method}", flush=True)
        return
    names = [line.strip() for line in args.members.read_text().splitlines() if line.strip()]
    views = [load_embedding(args.embedding_dir / name) for name in names]
    started = time.perf_counter()
    if len(views) == 1:
        embedding = views[0]
        info = {"method_applied": "identity", "reason": "one member"}
    else:
        embedding, info = FUNCTIONS[args.method](views)
        info = {"method_applied": args.method, **info}
    elapsed = time.perf_counter() - started
    embedding = np.asarray(embedding, dtype=np.float64)
    np.save(args.out / "embedding.npy", embedding)
    np.savetxt(args.out / "embedding.csv", embedding, delimiter=",")
    info.update({
        "seconds": elapsed,
        "n_members": len(views),
        "cap_hit": False,
        "converged": bool(info.get("converged", True)),
        "cache_hit": False,
    })
    write_record(args.out, info)
    print(f"done {args.method} members {len(views)} in {elapsed:.3f}s", flush=True)


if __name__ == "__main__":
    main()
