"""Build the comparison table from the frozen evaluation file."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path("/agent/repos/RashomonConsensusDR/research/checkpoint17c")

COLUMNS = [
    "name",
    "group",
    "intrinsic_triplet_balanced",
    "intrinsic_triplet_isometric",
    "arc_triplet_accuracy",
    "height_triplet_accuracy",
    "intrinsic_neighborhood",
    "intrinsic_procrustes",
    "ambient_trustworthiness",
    "ambient_continuity",
    "adjusted_lcmc_max",
    "native",
]


def main() -> None:
    evaluation = pd.read_csv(HERE / "work" / "evaluation.csv")
    losses = pd.read_csv(HERE / "work" / "candidate_losses.csv")
    candidates = evaluation[evaluation["group"] == "candidate"]
    members = candidates[candidates["primary_member"]]
    unaligned = candidates[candidates["weight"] == 0]
    rows = [
        {"name": "unaligned seed 0", **_pick(unaligned[unaligned["seed"] == 0].iloc[0])},
        {"name": "unaligned mean", **_mean(unaligned)},
        {"name": "lowest native loss", **_pick(candidates.loc[candidates["native"].idxmin()])},
        {"name": "highest ambient trustworthiness", **_pick(candidates.loc[candidates["ambient_trustworthiness"].idxmax()])},
        {"name": "Rashomon member mean", **_mean(members)},
        {"name": "oracle individual (diagnostic)", **_pick(candidates.loc[candidates["intrinsic_triplet_balanced"].idxmax()])},
    ]
    for arm, label in (
        ("cutoff", "Sun cutoff refit mean"),
        ("matched", "matched-pool refit mean"),
        ("ambient", "ambient-graph refit mean"),
    ):
        block = evaluation[evaluation["group"] == arm]
        if len(block):
            rows.append({"name": label, **_mean(block)})
            rows.append({"name": label.replace(" mean", " seed 0"), **_pick(block[block["name"].str.endswith("_s0")].iloc[0])})
    for name in ("comds", "locomds_tuned", "locomds_fixed", "locomds_adapted"):
        block = evaluation[evaluation["name"] == name]
        if len(block):
            rows.append({"name": name, **_pick(block.iloc[0])})
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "comparison_table.csv", index=False)
    print(table.to_string(index=False))


def _pick(row: pd.Series) -> dict:
    return {column: row[column] if column in row.index else None for column in COLUMNS if column not in ("name", "group")}


def _mean(frame: pd.DataFrame) -> dict:
    numeric = [column for column in COLUMNS if column not in ("name", "group") and column in frame.columns]
    return {column: float(frame[column].mean()) for column in numeric}


if __name__ == "__main__":
    main()
