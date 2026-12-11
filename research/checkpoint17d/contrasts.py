"""The six prespecified contrasts. Triplet rows are not treated as replications."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path("/agent/repos/RashomonConsensusDR/research/checkpoint17d")
METRIC = "intrinsic_triplet_balanced"


def value(frame: pd.DataFrame, method: str, condition: str) -> float | None:
    rows = frame[(frame["method"] == method) & (frame["condition"] == condition) & (frame["status"] == "ok")]
    if condition == "random":
        rows = frame[(frame["method"] == method) & (frame["condition"].str.startswith("random_")) & (frame["status"] == "ok")]
    if rows.empty or rows[METRIC].isna().all():
        return None
    return float(rows[METRIC].mean())


def main() -> None:
    frame = pd.read_csv(HERE / "work" / "evaluation.csv")
    methods = [
        "sun_refit", "comds", "locomds_tuned", "locomds_fixed", "locomds_pilot_cell",
        "procrustes_gpa", "procrustes_oneshot", "distance_mds", "spectral",
        "metaspec_kpca", "metaspec_umap", "multisne", "concat_pca",
    ]
    baselines = {
        "mean_rashomon_members": value(frame, "mean_rashomon_members", "baseline"),
        "lowest_native_loss": value(frame, "lowest_native_loss", "baseline"),
        "highest_trustworthiness": value(frame, "highest_trustworthiness", "baseline"),
        "sun_matched": value(frame, "sun_refit", "rashomon"),
    }
    rows = []
    for method in methods:
        restricted = value(frame, method, "rashomon")
        unrestricted = value(frame, method, "unrestricted")
        random_mean = value(frame, method, "random")
        n_random = int(((frame["method"] == method) & frame["condition"].str.startswith("random_") & (frame["status"] == "ok")).sum())
        item = {
            "method": method,
            "rashomon": restricted,
            "unrestricted": unrestricted,
            "random_mean": random_mean,
            "n_random": n_random,
            "rashomon_minus_unrestricted": None if restricted is None or unrestricted is None else restricted - unrestricted,
            "rashomon_minus_random": None if restricted is None or random_mean is None else restricted - random_mean,
            "rashomon_minus_member_mean": None if restricted is None or baselines["mean_rashomon_members"] is None else restricted - baselines["mean_rashomon_members"],
            "rashomon_minus_lowest_native": None if restricted is None or baselines["lowest_native_loss"] is None else restricted - baselines["lowest_native_loss"],
            "rashomon_minus_highest_trust": None if restricted is None or baselines["highest_trustworthiness"] is None else restricted - baselines["highest_trustworthiness"],
            "rashomon_minus_sun_matched": None if restricted is None or baselines["sun_matched"] is None else restricted - baselines["sun_matched"],
        }
        rows.append(item)
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "work" / "contrasts.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
