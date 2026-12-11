"""Checkpoint 17E runner.

Scientific scripts are copied into work/frozen when this process starts, and
the jobs call that copy. A change to the copy aborts the process.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/agent/repos/RashomonConsensusDR/redr")

from redr.diversity import (  # noqa: E402
    pairwise_distance_disagreement,
    pairwise_neighborhood_overlap,
    pairwise_procrustes,
)
from redr.metrics import _sample_triplets  # noqa: E402

from lib import (  # noqa: E402
    CHEAP_METHODS,
    CP17C,
    CP17D,
    DATASETS,
    DATA_SEEDS,
    EPSILONS,
    HERE,
    PYTHON,
    PYTHON_METHODS,
    R_METHODS,
    SUN,
    TRAIN_SEEDS,
    TUNED,
    WEIGHTS,
    WORK,
    cache_hit,
    candidate_name,
    copy_tree_files,
    epsilon_label,
    finished,
    load_embedding,
    mean_off_diagonal,
    member_digest,
    multiplicative,
    read_names,
    store_cache,
    write_names,
)

FROZEN_NAMES = [
    "lib.py",
    "run_r.R",
    "generate_data.R",
    "train_one.py",
    "train_cne.py",
    "prepare_pool.py",
    "fit_python.py",
    "fit_sun.py",
    "evaluate.py",
]
ENV = os.environ.copy()
ENV["R_LIBS_USER"] = "/home/ubuntu/R/library"
ENV["RENV_CONFIG_AUTOLOADER_ENABLED"] = "false"
ENV["OMP_NUM_THREADS"] = "1"
ENV["PYTHONPATH"] = "/agent/repos/RashomonConsensusDR/redr"
FROZEN_HASHES: dict[str, str] = {}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {message}"
    print(line, flush=True)
    path = WORK / "orchestrate.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(line + "\n")


def freeze() -> None:
    destination = WORK / "frozen"
    destination.mkdir(parents=True, exist_ok=True)
    for name in FROZEN_NAMES:
        shutil.copy2(HERE / name, destination / name)
        FROZEN_HASHES[name] = sha256_file(destination / name)
    (destination / "MANIFEST").write_text(json.dumps(FROZEN_HASHES, indent=2) + "\n")
    log("froze " + " ".join(f"{name}:{digest[:8]}" for name, digest in FROZEN_HASHES.items()))


def assert_frozen() -> None:
    for name, digest in FROZEN_HASHES.items():
        current = sha256_file(WORK / "frozen" / name)
        if current != digest:
            raise RuntimeError(f"frozen runner changed: {name}")


def run(command: list[str]) -> float:
    assert_frozen()
    started = time.perf_counter()
    log(" ".join(command))
    completed = subprocess.run(command, env=ENV, cwd=str(WORK / "frozen"))
    if completed.returncode != 0:
        raise RuntimeError(f"exit {completed.returncode}: {' '.join(command)}")
    return time.perf_counter() - started


def sample_memory(label: str) -> None:
    meminfo = Path("/proc/meminfo").read_text().splitlines()
    available = next(line for line in meminfo if line.startswith("MemAvailable"))
    rss = 0
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        status = entry / "status"
        try:
            for line in status.read_text().splitlines():
                if line.startswith("VmRSS:"):
                    rss += int(line.split()[1])
        except OSError:
            continue
    with (WORK / "memory_samples.log").open("a") as handle:
        handle.write(f"{label}\t{available}\trss_kb {rss}\n")


def write_identity(destination: Path, embedding: np.ndarray, method: str) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    np.save(destination / "embedding.npy", embedding)
    np.savetxt(destination / "embedding.csv", embedding, delimiter=",")
    (destination / "record.json").write_text(json.dumps({
        "method_applied": "identity",
        "reason": "one member",
        "aggregator": method,
        "seconds": 0,
        "cap_hit": False,
        "converged": True,
        "cache_hit": False,
    }, indent=2) + "\n")


def matching_archived_subset(names: list[str], embedding_dir: Path) -> str | None:
    """Reuse a Checkpoint 17D fit only when the member files are the same bytes.

    Every realization uses the same filenames, so a name match is not enough.
    """
    target = tuple(sorted(names))
    subset_dir = CP17D / "subsets"
    archived_dir = CP17C / "embeddings" / "swiss400" / "pacmap" / "pca"
    if not subset_dir.exists():
        return None
    for path in subset_dir.glob("*.txt"):
        if tuple(sorted(read_names(path))) != target:
            continue
        same = all((embedding_dir / name).read_bytes() == (archived_dir / name).read_bytes() for name in names)
        if same:
            return path.stem
    return None


def reuse_archived(method: str, subset: str, destination: Path) -> bool:
    source = CP17D / "outputs" / method / subset
    if not source.exists():
        return False
    copy_tree_files(source, destination)
    record = {
        "source": f"checkpoint17d outputs/{method}/{subset}",
        "method_applied": method,
        "cap_hit": False,
        "converged": True,
        "cache_hit": False,
    }
    text = destination / "record.txt"
    if text.exists():
        for line in text.read_text().splitlines():
            parts = line.split(maxsplit=1)
            if len(parts) == 2 and parts[0] in {"cap_hit", "cap", "converged", "niter", "seconds"}:
                key = "cap_hit" if parts[0] == "cap" else parts[0]
                record[key] = parts[1]
    (destination / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    return True


def fit_method(
    method: str,
    names: list[str],
    embedding_dir: Path,
    x_path: Path,
    destination: Path,
    graph_dir: Path,
    ambient_pairs: Path | None,
    rng_seed: int,
    allow_tuned: bool,
    work_cache: Path,
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    if finished(destination) or (destination / "UNEVALUATED").exists():
        return
    extra = str(rng_seed) if method in {"metaspec", "multisne"} else ""
    if method in {"locomds_fixed", "locomds_tuned", SUN}:
        extra = sha256_file(x_path)
    digest = member_digest(method, names, embedding_dir, extra)
    if cache_hit(work_cache, digest, destination):
        log(f"cache {method} {destination.name}")
        return
    archived = matching_archived_subset(names, embedding_dir)
    if archived is not None and reuse_archived(method, archived, destination):
        store_cache(work_cache, digest, destination)
        log(f"reused 17d {method} {archived}")
        return
    if method == TUNED and not allow_tuned:
        (destination / "UNEVALUATED").write_text(
            "No new 81-cell LoCoMDS grid. Checkpoint 17D fits are reused only when the member list matches.\n"
        )
        return
    if len(names) < 2 and method == SUN:
        (destination / "NOT_APPLICABLE").write_text(
            "Sun graph refinement is not run on one member.\n"
        )
        store_cache(work_cache, digest, destination)
        return
    if len(names) < 2 and method in PYTHON_METHODS + R_METHODS + [TUNED]:
        write_identity(destination, load_embedding(embedding_dir / names[0]), method)
        store_cache(work_cache, digest, destination)
        return
    members_file = destination / "members.txt"
    write_names(members_file, names)
    if method in PYTHON_METHODS:
        run([
            PYTHON, str(WORK / "frozen" / "fit_python.py"),
            "--method", method,
            "--members", str(members_file),
            "--embedding-dir", str(embedding_dir),
            "--out", str(destination),
        ])
    elif method in R_METHODS or method == TUNED:
        run([
            "Rscript", str(WORK / "frozen" / "run_r.R"),
            method, str(members_file), str(embedding_dir), str(x_path), str(destination), str(rng_seed),
        ])
    elif method == SUN:
        run([
            PYTHON, str(WORK / "frozen" / "fit_sun.py"),
            "--x", str(x_path),
            "--graph-dir", str(graph_dir),
            "--members", str(members_file),
            "--embedding-dir", str(embedding_dir),
            "--out", str(destination),
            "--mode", "sun",
        ])
    else:
        raise ValueError(method)
    sample_memory(f"{method} {destination}")
    store_cache(work_cache, digest, destination)


def conditions_for(subset_dir: Path, include_random: bool) -> list[tuple[str, Path]]:
    names = ["unrestricted", "rashomon", "cutoff"]
    if include_random:
        names.extend(f"random_{draw:02d}" for draw in range(10))
    return [(name, subset_dir / f"{name}.txt") for name in names]


def fit_pool(
    subset_dir: Path,
    embedding_dir: Path,
    x_path: Path,
    output_root: Path,
    graph_dir: Path,
    ambient_pairs: Path | None,
    rng_seed: int,
    allow_tuned_conditions: set[str],
    work_cache: Path,
) -> None:
    for condition, path in conditions_for(subset_dir, include_random=True):
        names = read_names(path)
        for method in CHEAP_METHODS + [TUNED]:
            fit_method(
                method, names, embedding_dir, x_path,
                output_root / method / condition,
                graph_dir, ambient_pairs, rng_seed,
                allow_tuned=condition in allow_tuned_conditions,
                work_cache=work_cache,
            )
    if ambient_pairs is not None:
        ambient_out = output_root / "ambient_refit" / "baseline"
        if not finished(ambient_out):
            run([
                PYTHON, str(WORK / "frozen" / "fit_sun.py"),
                "--x", str(x_path),
                "--graph-dir", str(graph_dir),
                "--ambient-pairs", str(ambient_pairs),
                "--members", str(subset_dir / "unrestricted.txt"),
                "--embedding-dir", str(embedding_dir),
                "--out", str(ambient_out),
                "--mode", "ambient",
            ])


def evaluate_block(
    work: Path,
    output_root: Path,
    embedding_dir: Path,
    triplets: Path,
    dataset: str,
    data_seed: int,
    block: str,
    csv_name: str,
) -> None:
    run([
        PYTHON, str(WORK / "frozen" / "evaluate.py"),
        "--work", str(work),
        "--output-root", str(output_root),
        "--embedding-dir", str(embedding_dir),
        "--triplets", str(triplets),
        "--dataset", dataset,
        "--data-seed", str(data_seed),
        "--block", block,
        "--csv", str(WORK / "evaluations" / csv_name),
    ])


def stage_verify() -> None:
    report_path = WORK / "verification" / "report.json"
    if report_path.exists():
        log("verification report exists")
        return
    embedding_dir = CP17C / "embeddings" / "swiss400" / "pacmap" / "pca"
    x_path = CP17C / "X.csv"
    jobs = [
        ("locomds_tuned", CP17D / "subsets" / "cutoff.txt", WORK / "verification" / "locomds_tuned_cutoff"),
        ("multisne", CP17D / "subsets" / "random_02.txt", WORK / "verification" / "multisne_random_02"),
    ]
    comparisons = []
    for method, members, destination in jobs:
        if not finished(destination):
            names = read_names(members)
            write_names(destination / "members.txt", names)
            run([
                "Rscript", str(WORK / "frozen" / "run_r.R"),
                method, str(destination / "members.txt"), str(embedding_dir), str(x_path), str(destination), "331",
            ])
        old = np.loadtxt(CP17D / "outputs" / method / members.stem / "embedding.csv", delimiter=",")
        new = np.loadtxt(destination / "embedding.csv", delimiter=",")
        from redr.diversity import procrustes_rmse

        comparisons.append({
            "method": method,
            "subset": members.stem,
            "shape": list(new.shape),
            "finite": bool(np.isfinite(new).all()),
            "max_abs_difference": float(np.max(np.abs(old - new))),
            "procrustes_rmse": float(procrustes_rmse(old, new)),
            "checkpoint17d_scores_replaced": False,
        })
        log(f"verify {method} max abs {comparisons[-1]['max_abs_difference']}")
    report_path.write_text(json.dumps(comparisons, indent=2) + "\n")


def stage_epsilon() -> None:
    losses = pd.read_csv(CP17C / "candidate_losses.csv")
    minimum = float(losses["native"].min())
    diversity_path = WORK / "epsilon" / "diversity.jsonl"
    if diversity_path.exists():
        diversity_path.unlink()
    embedding_dir = CP17C / "embeddings" / "swiss400" / "pacmap" / "pca"
    subset_dir = WORK / "epsilon" / "subsets"
    rows = []
    for epsilon in EPSILONS:
        label = "eps_" + epsilon_label(epsilon)
        chosen = losses[losses["native"].map(lambda value: multiplicative(value, minimum, epsilon))]
        names = chosen["file"].tolist()
        write_names(subset_dir / f"{label}.txt", names)
        rows.append({
            "tolerance": label,
            "count": len(names),
            "fraction": len(names) / len(losses),
            "native_min": float(chosen["native"].min()) if len(chosen) else np.nan,
            "native_max": float(chosen["native"].max()) if len(chosen) else np.nan,
            "members": ";".join(names),
        })
        if len(names) >= 2:
            views = [load_embedding(embedding_dir / name) for name in names]
            with (WORK / "epsilon" / "diversity.jsonl").open("a") as handle:
                handle.write(json.dumps({
                    "tolerance": label,
                    "count": len(names),
                    "mean_procrustes": mean_off_diagonal(pairwise_procrustes(views)),
                    "mean_neighborhood_overlap": mean_off_diagonal(pairwise_neighborhood_overlap(views, k=10)),
                    "mean_distance_disagreement": mean_off_diagonal(pairwise_distance_disagreement(views)),
                }) + "\n")
    membership = pd.DataFrame(rows)
    membership.to_csv(WORK / "epsilon" / "membership.csv", index=False)
    x_path = CP17C / "X.csv"
    graph_dir = WORK / "epsilon" / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)
    ambient = CP17C / "generated_pairs" / "swiss400_pair_neighbors_2.npy"
    for row in rows:
        names = [item for item in row["members"].split(";") if item]
        for method in CHEAP_METHODS + [TUNED]:
            fit_method(
                method, names, embedding_dir, x_path,
                WORK / "epsilon" / "outputs" / method / row["tolerance"],
                graph_dir, ambient, 331, allow_tuned=False, work_cache=WORK,
            )
    # Enriched losses live beside a view of the archived sample so evaluation can read one directory.
    view = WORK / "epsilon" / "sample"
    view.mkdir(parents=True, exist_ok=True)
    for name in ("X.csv", "latent_t_height.csv", "candidate_losses.csv"):
        if not (view / name).exists():
            shutil.copy2(CP17C / name, view / name)
    evaluate_block(
        view,
        WORK / "epsilon" / "outputs",
        embedding_dir,
        CP17C / "evaluation_triplets.npy",
        "swiss",
        331,
        "epsilon",
        "epsilon.csv",
    )
    (WORK / "epsilon" / "STAGE_A_DONE").write_text("epsilon sweep scored\n")
    log("stage A done")


def ensure_triplets(work: Path, seed: int) -> None:
    path = work / "triplets.npy"
    if path.exists():
        return
    n = len(np.loadtxt(work / "X.csv", delimiter=","))
    triplets = _sample_triplets(n, 4000, np.random.default_rng(seed))
    np.save(path, triplets)


def stage_realization(dataset: str, seed: int) -> None:
    work = WORK / "realizations" / f"{dataset}_s{seed}"
    if not (work / "X.csv").exists():
        run(["Rscript", str(WORK / "frozen" / "generate_data.R"), dataset, str(seed), str(work)])
    ensure_triplets(work, seed)
    for weight in WEIGHTS:
        for train_seed in TRAIN_SEEDS:
            run([
                PYTHON, str(WORK / "frozen" / "train_one.py"),
                "--work", str(work),
                "--weight", str(weight),
                "--seed", str(train_seed),
            ])
    if not (work / "subsets" / "rashomon.txt").exists():
        run([
            PYTHON, str(WORK / "frozen" / "prepare_pool.py"),
            "--work", str(work),
            "--objective", "pacmap",
            "--data-seed", str(seed),
            "--pair-dir", str(work / "generated_pairs"),
        ])
    allow = {"unrestricted", "rashomon"} if seed == 44001 else set()
    fit_pool(
        work / "subsets",
        work / "embeddings",
        work / "X.csv",
        work / "outputs",
        work / "graphs",
        work / "generated_pairs" / "pair_neighbors_2.npy",
        seed,
        allow,
        WORK,
    )
    evaluate_block(
        work, work / "outputs", work / "embeddings", work / "triplets.npy",
        dataset, seed, "realization", f"{dataset}_s{seed}.csv",
    )
    log(f"realization {dataset} {seed} scored")


def stage_objective(objective: str) -> None:
    source = WORK / "realizations" / "swiss_s44001"
    work = WORK / "pilot" / objective
    work.mkdir(parents=True, exist_ok=True)
    for name in ("X.csv", "latent_t_height.csv", "arc_length.csv", "triplets.npy"):
        if not (work / name).exists():
            shutil.copy2(source / name, work / name)
    measured = False
    for weight in WEIGHTS:
        for seed in TRAIN_SEEDS:
            destination = work / "embeddings" / candidate_name(weight, seed)
            if destination.exists():
                continue
            elapsed = run([
                PYTHON, str(WORK / "frozen" / "train_cne.py"),
                "--work", str(work),
                "--objective", objective,
                "--weight", str(weight),
                "--seed", str(seed),
            ])
            if not measured and elapsed > 300:
                (work / "STOPPED_FOR_TIME").write_text(
                    f"The first {objective} fit took {elapsed:.1f}s. Remaining fits were not started.\n"
                )
                log(f"{objective} stopped after {elapsed:.1f}s")
                return
            measured = True
    if (work / "STOPPED_FOR_TIME").exists():
        return
    if not (work / "subsets" / "rashomon.txt").exists():
        run([
            PYTHON, str(WORK / "frozen" / "prepare_pool.py"),
            "--work", str(work),
            "--objective", objective,
            "--data-seed", "44001",
            "--pair-dir", str(source / "generated_pairs"),
        ])
    fit_pool(
        work / "subsets",
        work / "embeddings",
        work / "X.csv",
        work / "outputs",
        work / "graphs",
        source / "generated_pairs" / "pair_neighbors_2.npy",
        44001,
        set(),
        WORK,
    )
    evaluate_block(
        work, work / "outputs", work / "embeddings", work / "triplets.npy",
        "swiss", 44001, f"pilot_{objective}", f"pilot_{objective}.csv",
    )
    log(f"pilot {objective} scored")


def self_check() -> None:
    marker = WORK / "self_check" / "OK"
    if marker.exists():
        return
    directory = WORK / "self_check"
    embedding_dir = directory / "embeddings"
    embedding_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for name in ("a.npy", "b.npy"):
        values = rng.normal(size=(20, 2))
        np.save(embedding_dir / name, values)
        np.savetxt(embedding_dir / f"{name[:-4]}.csv", values, delimiter=",")
    x_path = directory / "X.csv"
    np.savetxt(x_path, rng.normal(size=(20, 3)), delimiter=",")
    first = directory / "out1"
    second = directory / "out2"
    names = ["a.npy", "b.npy"]
    fit_method("procrustes_oneshot", names, embedding_dir, x_path, first, directory / "graphs", None, 0, False, directory)
    fit_method("procrustes_oneshot", names, embedding_dir, x_path, second, directory / "graphs", None, 0, False, directory)
    record = json.loads((second / "record.json").read_text())
    if not record.get("cache_hit"):
        raise RuntimeError("content cache did not hit on the second call")
    if not np.allclose(np.load(first / "embedding.npy"), np.load(second / "embedding.npy")):
        raise RuntimeError("cached embedding differs")
    single = directory / "single"
    fit_method("comds", ["a.npy"], embedding_dir, x_path, single, directory / "graphs", None, 0, False, directory)
    if json.loads((single / "record.json").read_text())["method_applied"] != "identity":
        raise RuntimeError("singleton was not returned unchanged")
    sun = directory / "sun_single"
    fit_method(SUN, ["a.npy"], embedding_dir, x_path, sun, directory / "graphs", None, 0, False, directory)
    if not (sun / "NOT_APPLICABLE").exists():
        raise RuntimeError("singleton Sun was run")
    marker.write_text("cache and singleton checks passed\n")
    log("self check passed")


def concat_scores() -> None:
    frames = [pd.read_csv(path) for path in sorted((WORK / "evaluations").glob("*.csv"))]
    if not frames:
        return
    pd.concat(frames, ignore_index=True).to_csv(WORK / "evaluation.csv", index=False)


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    lock = WORK / "RUNNING"
    if lock.exists():
        pid = int(lock.read_text().strip())
        try:
            os.kill(pid, 0)
        except OSError:
            pass
        else:
            raise SystemExit(f"runner already active as pid {pid}")
    lock.write_text(str(os.getpid()))
    try:
        freeze()
        self_check()
        stage_verify()
        if not (WORK / "epsilon" / "STAGE_A_DONE").exists():
            stage_epsilon()
        concat_scores()
        order = [(dataset, 44001) for dataset in DATASETS]
        order.extend((dataset, seed) for dataset in DATASETS for seed in DATA_SEEDS if seed != 44001)
        for dataset, seed in order:
            marker = WORK / "evaluations" / f"{dataset}_s{seed}.csv"
            if marker.exists():
                continue
            stage_realization(dataset, seed)
            concat_scores()
        if (WORK / "evaluations" / "swiss_s44001.csv").exists():
            for objective in ("umap", "infonce"):
                marker = WORK / "evaluations" / f"pilot_{objective}.csv"
                stopped = WORK / "pilot" / objective / "STOPPED_FOR_TIME"
                if marker.exists() or stopped.exists():
                    continue
                stage_objective(objective)
                concat_scores()
        log("runner finished the stages that were still open")
    finally:
        if lock.exists() and lock.read_text().strip() == str(os.getpid()):
            lock.unlink()


if __name__ == "__main__":
    main()
