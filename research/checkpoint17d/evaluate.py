"""Score every archived aggregation on the Checkpoint 17C frozen triplets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.manifold import trustworthiness

ROOT = Path("/agent/repos/RashomonConsensusDR")
sys.path.insert(0, str(ROOT / "redr"))

from redr.intrinsic import intrinsic_recovery  # noqa: E402
from redr.metrics import continuity, lcmc  # noqa: E402

HERE = ROOT / "research" / "checkpoint17d"
POOL = ROOT / "research" / "checkpoint17c" / "work"


def author_ks() -> list[int]:
    return json.loads((POOL / "adjusted_lcmc_ks.json").read_text())


def score(name: str, condition: str, draw: str, embedding: np.ndarray, ambient, latent, triplets, ks) -> dict:
    recovery = intrinsic_recovery(latent, embedding, triplets=triplets, k=10)
    return {
        "method": name,
        "condition": condition,
        "draw": draw,
        **recovery,
        "ambient_trustworthiness": float(trustworthiness(ambient, embedding, n_neighbors=10)),
        "ambient_continuity": float(continuity(ambient, embedding, 10)),
        "adjusted_lcmc_max": float(max(lcmc(ambient, embedding, k) for k in ks)),
        "status": "ok",
    }


def add_embedding(rows, method, condition, draw, embedding, ambient, latent, triplets, ks) -> None:
    rows.append(score(method, condition, draw, np.asarray(embedding, dtype=float), ambient, latent, triplets, ks))


def main() -> None:
    ambient = np.loadtxt(POOL / "X.csv", delimiter=",")
    latent = np.loadtxt(POOL / "latent_t_height.csv", delimiter=",")
    triplets = np.load(POOL / "evaluation_triplets.npy")
    ks = author_ks()
    rows = []
    outputs = HERE / "work" / "outputs"
    python_methods = ["procrustes_oneshot", "procrustes_gpa", "distance_mds", "spectral", "concat_pca", "comds", "locomds_tuned", "locomds_fixed", "locomds_pilot_cell", "multisne"]
    conditions = ["unrestricted", "rashomon", "cutoff"] + [f"random_{index:02d}" for index in range(10)]
    for method in python_methods:
        for condition in conditions:
            directory = outputs / method / condition
            failed = directory / "FAILED.txt"
            path = directory / "embedding.npy"
            csv_path = directory / "embedding.csv"
            draw = condition.replace("random_", "") if condition.startswith("random_") else ""
            if failed.exists() and not path.exists() and not csv_path.exists():
                rows.append({"method": method, "condition": condition, "draw": draw, "status": "failed"})
                continue
            if path.exists():
                add_embedding(rows, method, condition, draw, np.load(path), ambient, latent, triplets, ks)
            elif csv_path.exists():
                add_embedding(rows, method, condition, draw, np.loadtxt(csv_path, delimiter=","), ambient, latent, triplets, ks)
            else:
                rows.append({"method": method, "condition": condition, "draw": draw, "status": "missing"})
    for condition in conditions:
        directory = outputs / "metaspec" / condition
        draw = condition.replace("random_", "") if condition.startswith("random_") else ""
        if (directory / "FAILED.txt").exists():
            for method in ("metaspec_kpca", "metaspec_umap"):
                rows.append({"method": method, "condition": condition, "draw": draw, "status": "failed"})
            continue
        for method, filename in (("metaspec_kpca", "kpca.csv"), ("metaspec_umap", "umap.csv")):
            path = directory / filename
            if path.exists():
                add_embedding(rows, method, condition, draw, np.loadtxt(path, delimiter=","), ambient, latent, triplets, ks)
            else:
                rows.append({"method": method, "condition": condition, "draw": draw, "status": "missing"})
    for condition in conditions:
        directory = outputs / "sun_refit" / condition
        draw = condition.replace("random_", "") if condition.startswith("random_") else ""
        seeds = []
        for seed in (0, 1, 2):
            path = directory / f"seed_{seed}.npy"
            if not path.exists():
                continue
            scored = score(f"sun_refit_s{seed}", condition, draw, np.load(path), ambient, latent, triplets, ks)
            rows.append(scored)
            seeds.append(scored)
        if len(seeds) == 3:
            numeric = [key for key in seeds[0] if key not in ("method", "condition", "draw", "status")]
            mean = {"method": "sun_refit", "condition": condition, "draw": draw, "status": "ok"}
            frame = pd.DataFrame(seeds)
            for key in numeric:
                mean[key] = float(frame[key].mean())
            rows.append(mean)
        elif not seeds:
            rows.append({"method": "sun_refit", "condition": condition, "draw": draw, "status": "missing"})
    previous = pd.read_csv(POOL / "evaluation.csv")
    candidates = previous[previous["group"] == "candidate"]
    members = candidates[candidates["primary_member"]]
    unaligned = candidates[candidates["weight"] == 0]
    def baseline(name, frame):
        row = {"method": name, "condition": "baseline", "draw": "", "status": "ok"}
        for column in (
            "intrinsic_triplet_balanced", "intrinsic_triplet_isometric", "arc_triplet_accuracy",
            "height_triplet_accuracy", "intrinsic_neighborhood", "intrinsic_procrustes",
            "ambient_trustworthiness", "ambient_continuity", "adjusted_lcmc_max",
        ):
            row[column] = float(frame[column].mean())
        return row
    rows.append(baseline("mean_unaligned", unaligned))
    rows.append(baseline("mean_unrestricted_candidates", candidates))
    rows.append(baseline("mean_rashomon_members", members))
    rows.append(baseline("lowest_native_loss", candidates.loc[[candidates["native"].idxmin()]]))
    rows.append(baseline("highest_trustworthiness", candidates.loc[[candidates["ambient_trustworthiness"].idxmax()]]))
    rows.append(baseline("oracle_individual", candidates.loc[[candidates["intrinsic_triplet_balanced"].idxmax()]]))
    ambient_rows = previous[previous["group"] == "ambient"]
    rows.append(baseline("ambient_graph_refit", ambient_rows))
    by_name = candidates.set_index("name")
    for path in sorted((HERE / "work" / "subsets").glob("*.txt")):
        names = []
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            weight, _ratio, seed = line.replace(".npy", "").split("_")
            names.append(f"pacmap_w{float(weight):g}_s{int(seed)}")
        block = by_name.loc[names]
        row = baseline("mean_subset_members", block)
        row["condition"] = path.stem
        row["draw"] = path.stem.replace("random_", "") if path.stem.startswith("random_") else ""
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / "work" / "evaluation.csv", index=False)
    ok = frame[frame["status"] == "ok"]
    print(ok.groupby("method").size().to_string())
    print("missing", int((frame["status"] == "missing").sum()), "failed", int((frame["status"] == "failed").sum()))


if __name__ == "__main__":
    main()
