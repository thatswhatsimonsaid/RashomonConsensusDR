"""Point the epsilon-0.05 consensus files at the Checkpoint 17C archives."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path("/agent/repos/RashomonConsensusDR/research")
SOURCE = ROOT / "checkpoint17c" / "work" / "consensus"
DEST = ROOT / "checkpoint17d" / "work" / "outputs"


def place(method: str, filename: str, seconds: float, note: str) -> None:
    directory = DEST / method / "rashomon"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "embedding.csv"
    if not target.exists():
        shutil.copy(SOURCE / filename, target)
    (directory / "record.json").write_text(json.dumps({
        "status": "reused",
        "source": str(SOURCE / filename),
        "seconds": seconds,
        "note": note,
    }, indent=2) + "\n")


def main() -> None:
    place("comds", "comds.csv", 36.613, "Checkpoint 17C CoMDS on the epsilon 0.05 subset")
    place("locomds_tuned", "locomds_tuned.csv", 1176.752, "Checkpoint 17C tuned LoCoMDS, tau 10, percentile 0.4")
    place("locomds_fixed", "locomds_fixed.csv", 10.827, "Checkpoint 17C historical cell")
    place(
        "locomds_pilot_cell",
        "locomds_tuned.csv",
        1176.752,
        "On this subset the pilot cell is the tuned cell, so the embedding is the same file.",
    )
    for name in ("lcmc.csv", "cells.csv", "selection_scores.csv"):
        source = {
            "lcmc.csv": "locomds_lcmc.csv",
            "cells.csv": "locomds_cells.csv",
            "selection_scores.csv": "locomds_selection_scores.csv",
        }[name]
        target = DEST / "locomds_tuned" / "rashomon" / name
        if not target.exists():
            shutil.copy(SOURCE / source, target)
    print("reused rashomon consensus")


if __name__ == "__main__":
    main()
