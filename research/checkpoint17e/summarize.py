"""Print the Checkpoint 17E tables from whatever evaluations are already on disk."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from contrasts import AGGREGATORS, primary_metric

WORK = Path("/agent/repos/RashomonConsensusDR/research/checkpoint17e/work")
DIFFS = [
    "restricted_minus_unrestricted",
    "restricted_minus_random",
    "restricted_minus_members",
    "restricted_minus_lowest_native",
    "restricted_minus_highest_trust",
    "restricted_minus_sun",
]


def main() -> None:
    frames = [pd.read_csv(path) for path in sorted((WORK / "evaluations").glob("*.csv"))]
    if not frames:
        print("no evaluations")
        return
    evaluation = pd.concat(frames, ignore_index=True)
    contrasts_path = WORK / "contrasts.csv"
    if contrasts_path.exists():
        contrasts = pd.read_csv(contrasts_path)
        primary = contrasts[contrasts["metric"].isin(["intrinsic_triplet_balanced", "within_cluster_trustworthiness"])]
        primary = primary[primary["block"] == "realization"]
        print("\nPRIMARY CONTRASTS")
        show = ["dataset", "data_seed", "method", "restricted", "unrestricted", *DIFFS, "random_draws_scored", "random_above_restricted"]
        print(primary[show].to_string(index=False))
        print("\nWINS, mean difference > 0")
        for column in DIFFS:
            wins = primary.groupby("method")[column].apply(lambda values: int((values > 0).sum()))
            scored = primary.groupby("method")[column].apply(lambda values: int(values.notna().sum()))
            means = primary.groupby(["dataset", "method"])[column].mean()
            print(f"\n{column}")
            print(pd.DataFrame({"wins": wins, "scored": scored}).to_string())
            print(means.unstack("method").T.to_string())
    epsilon = evaluation[evaluation["block"] == "epsilon"]
    if len(epsilon):
        print("\nEPSILON PRIMARY")
        rows = epsilon[(epsilon["status"] == "scored") & epsilon["method"].isin(AGGREGATORS)]
        pivot = rows.pivot_table(index="method", columns="condition", values="intrinsic_triplet_balanced", aggfunc="first")
        print(pivot.reindex(AGGREGATORS).to_string())
        print("\nEPSILON STATUS")
        print(epsilon.groupby(["method", "status"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
