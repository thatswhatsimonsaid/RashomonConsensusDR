"""Nested native-loss inclusion paths. Resumes from finished output directories."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    CP17E_CODE,
    HERE,
    PRIMARY,
    PYTHON_METHODS,
    WORK,
    assert_protocol_committed,
    context_for,
    copy_saved,
    diversity_of,
    finished_embedding,
    fit_python,
    load_embedding,
    locate_saved,
    log,
    pools,
    run_r,
    save_embedding,
    score_file,
    write_json,
)

PATH_METHODS = [
    "procrustes_gpa",
    "procrustes_oneshot",
    "averaged_distance_mds",
    "concat_pca",
    "mean_affinity_spectral",
    "comds",
    "metaspec",
]
METASPEC_LIMIT_SECONDS = 180


def nested_sets(frame: pd.DataFrame) -> list[dict]:
    ordered = frame.sort_values(["native", "file"], kind="mergesort")
    minimum = float(ordered.native.min())
    scale = max(abs(minimum), 1e-8)
    sets = []
    for value in ordered.native.drop_duplicates().tolist():
        members = ordered.loc[ordered.native <= value + 1e-15]
        names = members.file.tolist()
        sets.append({
            "threshold_native": float(value),
            "epsilon_exact": (float(value) - minimum) / scale,
            "names": names,
            "n_retained": len(names),
            "retained_fraction": len(names) / len(ordered),
            "loss_min": float(members.native.min()),
            "loss_max": float(members.native.max()),
            "weights": members.weight.tolist(),
            "seeds": members.seed.astype(int).tolist(),
        })
    return sets


def candidate_table(pool: dict) -> pd.DataFrame:
    evaluation = pd.read_csv(CP17E_CODE / "work" / "evaluation.csv")
    block = pool["block"]
    rows = evaluation[
        (evaluation.block == block)
        & (evaluation.dataset == pool["dataset"])
        & (evaluation.data_seed == pool["data_seed"])
        & (evaluation.method == "candidate")
    ]
    return rows.set_index("condition")


def descriptors(pool: dict, sets: list[dict], losses: pd.DataFrame, scores: pd.DataFrame) -> None:
    rows = []
    for index, item in enumerate(sets, start=1):
        views = [load_embedding(pool["embedding_dir"] / name) for name in item["names"]]
        member_scores = scores.reindex(item["names"])
        balanced = member_scores[PRIMARY]
        record = {
            "pool": pool["pool"],
            "dataset": pool["dataset"],
            "data_seed": pool["data_seed"],
            "role": pool["role"],
            "step": index,
            "n_retained": item["n_retained"],
            "retained_fraction": item["retained_fraction"],
            "epsilon_exact": item["epsilon_exact"],
            "loss_min": item["loss_min"],
            "loss_max": item["loss_max"],
            "weight_min": min(item["weights"]),
            "weight_max": max(item["weights"]),
            "weight_mean": float(np.mean(item["weights"])),
            "n_distinct_weights": len(set(item["weights"])),
            "n_distinct_seeds": len(set(item["seeds"])),
            "seed_counts": ",".join(f"{seed}:{item['seeds'].count(seed)}" for seed in sorted(set(item["seeds"]))),
            "mean_individual_balanced": float(balanced.mean()),
            "best_individual_balanced": float(balanced.max()),
            "members": ";".join(item["names"]),
        }
        record.update(diversity_of(views))
        rows.append(record)
        directory = WORK / "inclusion" / pool["pool"] / f"step_{index:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "members.txt").write_text("\n".join(item["names"]) + "\n")
        write_json(directory / "threshold.json", {key: value for key, value in item.items() if key != "names"})
    pd.DataFrame(rows).to_csv(WORK / "inclusion" / pool["pool"] / "descriptors.csv", index=False)


def fit_one(pool: dict, step: int, method: str, names: list[str], skip_metaspec: bool) -> str:
    destination = WORK / "inclusion" / pool["pool"] / f"step_{step:02d}" / method
    if finished_embedding(destination) or (method == "metaspec" and (destination / "kpca.csv").exists()):
        return "exists"
    if method == "metaspec" and skip_metaspec:
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "UNEVALUATED").write_text("skipped after a Meta-Spec fit exceeded 180 seconds on this pool\n")
        return "skipped"
    saved = locate_saved(pool, method, names)
    if saved is not None:
        copy_saved(saved, destination, method)
        return "reused"
    if len(names) == 1 and method != "sun_refit":
        view = load_embedding(pool["embedding_dir"] / names[0])
        if method == "metaspec":
            destination.mkdir(parents=True, exist_ok=True)
            np.savetxt(destination / "kpca.csv", view, delimiter=",")
            np.savetxt(destination / "umap.csv", view, delimiter=",")
            write_json(destination / "record.json", {"method_applied": "identity", "converged": True, "cap_hit": False})
        else:
            save_embedding(destination, view, {"method_applied": "identity", "converged": True, "cap_hit": False, "seconds": 0})
        return "identity"
    if method in PYTHON_METHODS:
        views = [load_embedding(pool["embedding_dir"] / name) for name in names]
        started = time.perf_counter()
        embedding, info = fit_python(method, views)
        info["seconds"] = time.perf_counter() - started
        save_embedding(destination, embedding, info)
        return "fit"
    if method == "comds":
        members = WORK / "inclusion" / pool["pool"] / f"step_{step:02d}" / "members.txt"
        try:
            run_r(CP17E_CODE / "run_r.R", [
                "comds", str(members), str(pool["embedding_dir"]), str(pool["x_csv"]), str(destination), str(pool["data_seed"]),
            ])
        except RuntimeError as error:
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "FAILED").write_text(str(error))
            return "failed"
        return "fit"
    if method == "metaspec":
        members = WORK / "inclusion" / pool["pool"] / f"step_{step:02d}" / "members.txt"
        started = time.perf_counter()
        try:
            run_r(CP17E_CODE / "run_r.R", [
                "metaspec", str(members), str(pool["embedding_dir"]), str(pool["x_csv"]), str(destination), str(pool["data_seed"]),
            ])
        except RuntimeError as error:
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "FAILED").write_text(str(error))
            return "failed"
        elapsed = time.perf_counter() - started
        (destination / "wall_seconds.txt").write_text(f"{elapsed}\n")
        return "slow" if elapsed > METASPEC_LIMIT_SECONDS else "fit"
    return "unevaluated"


def score_pool(pool: dict, context: dict) -> list[dict]:
    rows = []
    root = WORK / "inclusion" / pool["pool"]
    for step_dir in sorted(root.glob("step_*")):
        threshold = json_load(step_dir / "threshold.json")
        members = (step_dir / "members.txt").read_text().strip().splitlines()
        for method in PATH_METHODS:
            destination = step_dir / method
            products = []
            if method == "metaspec":
                if (destination / "kpca.csv").exists():
                    products.append(("metaspec_kpca", destination / "kpca.csv"))
                if (destination / "umap.csv").exists():
                    products.append(("metaspec_umap", destination / "umap.csv"))
            elif (destination / "embedding.npy").exists():
                products.append((method, destination / "embedding.npy"))
            elif (destination / "embedding.csv").exists():
                products.append((method, destination / "embedding.csv"))
            status = "ok" if products else "unevaluated"
            if (destination / "FAILED").exists():
                status = "failed"
            if (destination / "UNEVALUATED").exists():
                status = "unevaluated"
            if not products:
                rows.append({
                    "pool": pool["pool"],
                    "step": int(step_dir.name.split("_")[1]),
                    "method": method,
                    "status": status,
                    "n_retained": len(members),
                    "epsilon_exact": threshold["epsilon_exact"],
                    "retained_fraction": threshold["retained_fraction"],
                })
                continue
            record = {}
            if (destination / "record.json").exists():
                record = json_load(destination / "record.json")
            elif (destination / "record.txt").exists():
                for line in (destination / "record.txt").read_text().splitlines():
                    parts = line.split(" ", 1)
                    if len(parts) == 2:
                        record[parts[0]] = parts[1]
            for product, path in products:
                scores = score_file(path, context, pool["data_seed"])
                row = {
                    "pool": pool["pool"],
                    "dataset": pool["dataset"],
                    "data_seed": pool["data_seed"],
                    "role": pool["role"],
                    "step": int(step_dir.name.split("_")[1]),
                    "method": product,
                    "status": status,
                    "n_retained": len(members),
                    "epsilon_exact": threshold["epsilon_exact"],
                    "retained_fraction": threshold["retained_fraction"],
                    "seconds": record.get("seconds"),
                    "cap_hit": record.get("cap_hit"),
                    "converged": record.get("converged"),
                    "method_applied": record.get("method_applied"),
                    "exploratory": True,
                }
                row.update(scores)
                rows.append(row)
        sun = locate_saved(pool, "sun_refit", members)
        if sun is None:
            rows.append({
                "pool": pool["pool"],
                "step": int(step_dir.name.split("_")[1]),
                "method": "sun_refit",
                "status": "unevaluated",
                "n_retained": len(members),
                "epsilon_exact": threshold["epsilon_exact"],
                "retained_fraction": threshold["retained_fraction"],
                "note": "no saved refit for this member set",
            })
        else:
            seed_scores = [score_file(sun / f"seed_{seed}.npy", context, pool["data_seed"]) for seed in (0, 1, 2)]
            mean = {}
            for key, value in seed_scores[0].items():
                if isinstance(value, (float, np.floating)):
                    mean[key] = float(np.mean([item[key] for item in seed_scores]))
            rows.append({
                "pool": pool["pool"],
                "dataset": pool["dataset"],
                "data_seed": pool["data_seed"],
                "role": pool["role"],
                "step": int(step_dir.name.split("_")[1]),
                "method": "sun_refit",
                "status": "reused",
                "n_retained": len(members),
                "epsilon_exact": threshold["epsilon_exact"],
                "retained_fraction": threshold["retained_fraction"],
                "exploratory": True,
                "reused_from": str(sun),
                **mean,
            })
    return rows


def json_load(path: Path) -> dict:
    import json
    return json.loads(path.read_text())


def main() -> None:
    assert_protocol_committed()
    all_rows = []
    descriptor_frames = []
    for pool in pools():
        losses = pd.read_csv(pool["losses"])
        sets = nested_sets(losses)
        scores = candidate_table(pool)
        descriptors(pool, sets, losses, scores)
        descriptor_frames.append(pd.read_csv(WORK / "inclusion" / pool["pool"] / "descriptors.csv"))
        context = context_for(pool)
        skip_metaspec = False
        for index, item in enumerate(sets, start=1):
            for method in PATH_METHODS:
                outcome = fit_one(pool, index, method, item["names"], skip_metaspec)
                if outcome == "slow":
                    skip_metaspec = True
                    log(f"{pool['pool']} step {index} metaspec exceeded 180s; later metaspec on this pool will be skipped")
                if outcome in {"fit", "failed", "slow"}:
                    log(f"{pool['pool']} step {index} {method} {outcome} n={item['n_retained']}")
        all_rows.extend(score_pool(pool, context))
        pd.DataFrame(all_rows).to_csv(WORK / "inclusion_scores.csv", index=False)
        log(f"inclusion scored {pool['pool']}")
    pd.concat(descriptor_frames, ignore_index=True).to_csv(WORK / "inclusion_descriptors.csv", index=False)
    log(f"inclusion rows {len(all_rows)}")


if __name__ == "__main__":
    main()
