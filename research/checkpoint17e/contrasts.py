"""Paired contrasts. The realization is the unit.

A missing condition stays missing. It is not filled with zero.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lib import read_names

AGGREGATORS = [
    "sun_refit",
    "comds",
    "locomds_fixed",
    "locomds_tuned",
    "procrustes_oneshot",
    "procrustes_gpa",
    "averaged_distance_mds",
    "mean_affinity_spectral",
    "metaspec_kpca",
    "metaspec_umap",
    "multisne",
    "concat_pca",
]


def primary_metric(dataset: str) -> str:
    if dataset == "gaussian":
        return "within_cluster_trustworthiness"
    return "intrinsic_triplet_balanced"


def one(frame: pd.DataFrame, method: str, condition: str, metric: str) -> float:
    rows = frame[(frame["method"] == method) & (frame["condition"] == condition) & (frame["status"] == "scored")]
    if rows.empty or metric not in rows.columns or pd.isna(rows.iloc[0][metric]):
        return np.nan
    return float(rows.iloc[0][metric])


def contrasts_for(frame: pd.DataFrame, metric: str, rashomon_names: list[str]) -> list[dict]:
    candidates = frame[(frame["method"] == "candidate") & (frame["status"] == "scored")]
    lowest = candidates.loc[candidates["native"].idxmin()]
    highest = candidates.loc[candidates["ambient_trustworthiness"].idxmax()]
    oracle = candidates.loc[candidates[metric].idxmax()] if metric in candidates.columns else None
    member_rows = candidates[candidates["condition"].isin(rashomon_names)]
    member_mean = float(member_rows[metric].mean()) if len(member_rows) and metric in member_rows else np.nan
    rows = []
    for method in AGGREGATORS:
        restricted = one(frame, method, "rashomon", metric)
        unrestricted = one(frame, method, "unrestricted", metric)
        random_values = []
        for condition in sorted(frame["condition"].unique()):
            if str(condition).startswith("random_"):
                value = one(frame, method, condition, metric)
                if np.isfinite(value):
                    random_values.append(value)
        random_mean = float(np.mean(random_values)) if random_values else np.nan
        sun = one(frame, "sun_refit", "rashomon", metric)
        record = {
            "method": method,
            "metric": metric,
            "restricted": restricted,
            "unrestricted": unrestricted,
            "random_mean": random_mean,
            "random_draws_scored": len(random_values),
            "member_mean": member_mean,
            "lowest_native": float(lowest[metric]),
            "lowest_native_file": lowest["condition"],
            "highest_trust": float(highest[metric]),
            "highest_trust_file": highest["condition"],
            "same_selection_baseline": bool(lowest["condition"] == highest["condition"]),
            "oracle": float(oracle[metric]) if oracle is not None else np.nan,
            "oracle_file": oracle["condition"] if oracle is not None else "",
            "sun_matched": sun,
            "restricted_minus_unrestricted": restricted - unrestricted,
            "restricted_minus_random": restricted - random_mean,
            "restricted_minus_members": restricted - member_mean,
            "restricted_minus_lowest_native": restricted - float(lowest[metric]),
            "restricted_minus_highest_trust": restricted - float(highest[metric]),
            "restricted_minus_sun": restricted - sun,
            "random_above_restricted": int(sum(value > restricted for value in random_values)) if np.isfinite(restricted) else np.nan,
        }
        rows.append(record)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--realizations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evaluation = pd.read_csv(args.evaluation)
    block = evaluation["block"].astype(str)
    evaluation = evaluation[block.eq("realization") | block.str.startswith("pilot_")]
    rows = []
    for (block, dataset, seed), group in evaluation.groupby(["block", "dataset", "data_seed"]):
        if str(block).startswith("pilot_"):
            subset = args.realizations.parent / "pilot" / str(block).split("_", 1)[1] / "subsets" / "rashomon.txt"
        else:
            subset = args.realizations / f"{dataset}_s{int(seed)}" / "subsets" / "rashomon.txt"
        names = read_names(subset) if subset.exists() else []
        for metric in [primary_metric(str(dataset)), "ambient_trustworthiness"]:
            for record in contrasts_for(group, metric, names):
                record.update({"block": block, "dataset": dataset, "data_seed": int(seed)})
                rows.append(record)
    frame = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(f"wrote {args.out} rows {len(frame)}", flush=True)


if __name__ == "__main__":
    main()
