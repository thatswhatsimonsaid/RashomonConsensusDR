"""Freeze the candidate subsets. The random draws do not look at any score."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("/agent/repos/RashomonConsensusDR/research")
POOL = ROOT / "checkpoint17c" / "work"
HERE = ROOT / "checkpoint17d"


def candidate_order() -> list[str]:
    return [line.strip() for line in (POOL / "candidate_order.txt").read_text().splitlines() if line.strip()]


def write_subsets() -> None:
    order = candidate_order()
    primary = [line.strip() for line in (POOL / "primary_members.txt").read_text().splitlines() if line.strip()]
    cutoff = [line.strip() for line in (POOL / "cutoff_members.txt").read_text().splitlines() if line.strip()]
    out = HERE / "work" / "subsets"
    out.mkdir(parents=True, exist_ok=True)
    (out / "unrestricted.txt").write_text("\n".join(order) + "\n")
    (out / "rashomon.txt").write_text("\n".join(primary) + "\n")
    (out / "cutoff.txt").write_text("\n".join(cutoff) + "\n")
    rng = np.random.default_rng(17017)
    draws = []
    for index in range(10):
        chosen = np.sort(rng.choice(len(order), size=6, replace=False))
        names = [order[int(item)] for item in chosen]
        (out / f"random_{index:02d}.txt").write_text("\n".join(names) + "\n")
        draws.append({"draw": index, "shared": index < 3, "members": names})
    (HERE / "work" / "random_draws.json").write_text(json.dumps(draws, indent=2) + "\n")
    print(f"subsets {len(list(out.glob('*.txt')))}")


if __name__ == "__main__":
    write_subsets()
