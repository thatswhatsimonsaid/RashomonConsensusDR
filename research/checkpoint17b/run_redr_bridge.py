"""Call redr.comds_bridge.fit_consensus on the archived manuscript embeddings."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/agent/repos/RashomonConsensusDR")
sys.path.insert(0, str(ROOT / "redr"))
os.environ.setdefault("R_LIBS_USER", "/home/ubuntu/R/library")
os.environ.setdefault("RENV_CONFIG_AUTOLOADER_ENABLED", "false")

from redr.comds_bridge import fit_consensus  # noqa: E402


def load_inputs(directory: Path) -> list[np.ndarray]:
    order = (directory / "inputs" / "order.txt").read_text().splitlines()
    return [
        np.loadtxt(directory / "inputs" / f"{name}.csv", delimiter=",")
        for name in order
        if name
    ]


def main() -> None:
    archive = ROOT / "research/checkpoint17b/archive/gaussian"
    embeddings = load_inputs(archive)
    jobs = [
        ("comds", "bridge_redr_comds", {}),
        ("locomds", "bridge_redr_tau10", {"tau": 10.0, "percentile": 0.5}),
        ("locomds", "bridge_redr_tau0.1", {"tau": 0.1, "percentile": 0.5}),
    ]
    for kind, name, extra in jobs:
        out = archive / name
        meta = fit_consensus(embeddings, out, kind=kind, **extra)
        np.savetxt(out / "gspace_copy.csv", meta["embedding"], delimiter=",")
        print(name, "stress", meta["stress"], "niter", meta["niter"], "seconds", meta["seconds"])


if __name__ == "__main__":
    main()
