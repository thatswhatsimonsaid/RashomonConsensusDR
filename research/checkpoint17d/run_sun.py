"""Sun graph refinement on one subset.

The cutoff subset reuses the Checkpoint 17C released-pipeline refits.
The epsilon 0.05 subset reuses the Checkpoint 17C matched-pool refits.
Every other subset is a new matched-pool adaptation: same scorer and refit,
different member list, same seed-2 neighbor graph.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/agent/repos/RashomonConsensusDR/research")
sys.path.insert(0, str(ROOT / "checkpoint17c"))

from refine import load_members, refit, select_edges  # noqa: E402

HERE = ROOT / "checkpoint17d"
POOL = ROOT / "checkpoint17c" / "work"


def copy_existing(source: Path, destination: Path, label: str) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for seed in (0, 1, 2):
        target = destination / f"seed_{seed}.npy"
        if not target.exists():
            shutil.copy(source / f"seed_{seed}.npy", target)
    if not (destination / "edges.npy").exists() and (source / "edges.npy").exists():
        shutil.copy(source / "edges.npy", destination / "edges.npy")
    (destination / "record.json").write_text(json.dumps({
        "status": "reused",
        "source": str(source),
        "label": label,
    }, indent=2) + "\n")
    print(f"reused {label}", flush=True)


def main() -> None:
    subset = sys.argv[1]
    destination = HERE / "work" / "outputs" / "sun_refit" / subset
    if subset == "cutoff":
        copy_existing(POOL / "refits" / "cutoff", destination, "released cutoff pipeline from Checkpoint 17C")
        return
    if subset == "rashomon":
        copy_existing(POOL / "refits" / "matched", destination, "matched-pool adaptation from Checkpoint 17C")
        return
    if all((destination / f"seed_{seed}.npy").exists() for seed in (0, 1, 2)):
        print(f"exists sun {subset}", flush=True)
        return
    destination.mkdir(parents=True, exist_ok=True)
    names = [line.strip() for line in (HERE / "work" / "subsets" / f"{subset}.txt").read_text().splitlines() if line.strip()]
    x = np.loadtxt(POOL / "X.csv", delimiter=",")
    graph = np.load(POOL / "large_NN_graphs" / "swiss400_large_NN_graph_2.npy")
    edges, scores = select_edges(load_members(POOL, names), graph)
    np.save(destination / "edges.npy", edges)
    (destination / "members.txt").write_text("\n".join(names) + "\n")
    times = {}
    for seed in (0, 1, 2):
        started = time.perf_counter()
        embedding = refit(x, edges, seed)
        elapsed = time.perf_counter() - started
        np.save(destination / f"seed_{seed}.npy", embedding)
        times[str(seed)] = elapsed
        print(f"sun {subset} seed {seed} {elapsed:.1f}s", flush=True)
    (destination / "record.json").write_text(json.dumps({
        "status": "ok",
        "label": "matched-pool adaptation",
        "seconds": times,
        "n_edges": int(len(edges)),
        "n_score_rows": int(len(scores)),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
