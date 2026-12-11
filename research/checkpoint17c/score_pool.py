"""Score the fixed candidate pool and write membership and diversity tables.

Intrinsic triplet accuracy is not computed here. Membership uses only the
terminal native loss.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ROOT = Path("/agent/repos/RashomonConsensusDR")
HERE = ROOT / "research" / "checkpoint17c"
sys.path.insert(0, str(ROOT / "redr"))
sys.path.insert(0, str(ROOT / "research" / "checkpoint17a"))

from evaluate_native_objective import terminal_native, trainer_component  # noqa: E402
from rashomon_paper import additive_member, alignment_penalty  # noqa: E402
from redr.diversity import (  # noqa: E402
    pairwise_distance_disagreement,
    pairwise_neighborhood_overlap,
    pairwise_procrustes,
)


EPSILONS = [0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, float("inf")]
DELTAS = [0, 0.01, 0.05, 0.1, 0.5]
PRIMARY = 0.05


def weight_token(weight: float) -> str:
    return format(weight, ".10g")


def multiplicative(loss: float, minimum: float, epsilon: float) -> bool:
    if epsilon == float("inf"):
        return True
    return float(loss) <= float(minimum) + float(epsilon) * max(abs(float(minimum)), 1e-8)


def main() -> None:
    work = HERE / "work"
    protocol = json.loads((HERE / "protocol.json").read_text())
    x = np.loadtxt(work / "X.csv", delimiter=",")
    pair_dir = work / "generated_pairs"
    common = {
        "nn": np.load(pair_dir / "swiss400_pair_neighbors_0.npy"),
        "mn": np.load(pair_dir / "swiss400_pair_MNs_0.npy"),
        "fp": np.load(pair_dir / "swiss400_pair_FPs_0.npy"),
    }
    pca_target = PCA(n_components=2).fit_transform(x)
    np.save(work / "pca_alignment_target.npy", pca_target)

    rows = []
    embedding_dir = work / "embeddings" / "swiss400" / "pacmap" / "pca"
    names = sorted(embedding_dir.glob("*.npy"), key=lambda path: path.name)
    embeddings = []
    for path in names:
        weight_s, _missing_s, seed_s = path.stem.split("_")
        weight = float(weight_s)
        seed = int(seed_s)
        embedding = np.load(path).astype(np.float64)
        np.savetxt(path.with_suffix(".csv"), embedding, delimiter=",")
        nn = trainer_component(embedding, common["nn"], 10, "nn")
        fp = trainer_component(embedding, common["fp"], 20, "fp")
        mn = trainer_component(embedding, common["mn"], 5, "mn")
        rows.append({
            "file": path.name,
            "weight": weight,
            "seed": seed,
            "nn": nn,
            "fp": fp,
            "mn": mn,
            "native": terminal_native(nn, fp, mn),
            "alignment_on_fp": alignment_penalty(embedding, pca_target, common["fp"]),
            "alignment_on_nn": alignment_penalty(embedding, pca_target, common["nn"]),
        })
        embeddings.append(embedding)
    frame = pd.DataFrame(rows).sort_values(["weight", "seed"]).reset_index(drop=True)
    embeddings = [embeddings[names.index(embedding_dir / name)] for name in frame["file"]]
    minimum = float(frame["native"].min())
    frame["gap"] = frame["native"] - minimum
    frame["relative_gap"] = frame["gap"] / max(abs(minimum), 1e-8)
    frame["sun_cutoff"] = frame["weight"] <= protocol["selection"]["sun_released_cutoff"]
    frame["primary_member"] = [
        multiplicative(loss, minimum, PRIMARY) for loss in frame["native"]
    ]
    for delta in DELTAS:
        frame[f"additive_{delta}"] = [
            additive_member(loss, minimum, delta) for loss in frame["native"]
        ]
    frame.to_csv(work / "candidate_losses.csv", index=False)

    counts = []
    for epsilon in EPSILONS:
        label = "infinity" if epsilon == float("inf") else str(epsilon)
        counts.append({
            "rule": "multiplicative",
            "tolerance": label,
            "members": int(sum(multiplicative(loss, minimum, epsilon) for loss in frame["native"])),
        })
    for delta in DELTAS:
        counts.append({
            "rule": "additive",
            "tolerance": str(delta),
            "members": int(frame[f"additive_{delta}"].sum()),
        })
    counts.append({
        "rule": "sun_cutoff",
        "tolerance": "0.01",
        "members": int(frame["sun_cutoff"].sum()),
    })
    count_frame = pd.DataFrame(counts)
    count_frame.to_csv(work / "membership_counts.csv", index=False)

    order = frame["file"].tolist()
    (work / "candidate_order.txt").write_text("\n".join(order) + "\n")
    primary = frame.loc[frame["primary_member"], "file"].tolist()
    (work / "primary_members.txt").write_text("\n".join(primary) + "\n")
    cutoff = frame.loc[frame["sun_cutoff"], "file"].tolist()
    (work / "cutoff_members.txt").write_text("\n".join(cutoff) + "\n")

    procrustes = pairwise_procrustes(embeddings)
    overlap = pairwise_neighborhood_overlap(embeddings, k=10)
    distance = pairwise_distance_disagreement(embeddings)
    np.save(work / "pairwise_procrustes.npy", procrustes)
    np.save(work / "pairwise_neighborhood_overlap.npy", overlap)
    np.save(work / "pairwise_distance_disagreement.npy", distance)

    labels = [f"{row.weight:g}/s{row.seed}" for row in frame.itertuples()]
    same_weight = []
    same_seed = []
    cross = []
    for i in range(len(frame)):
        for j in range(i + 1, len(frame)):
            item = procrustes[i, j]
            if frame.loc[i, "weight"] == frame.loc[j, "weight"]:
                same_weight.append(item)
            elif frame.loc[i, "seed"] == frame.loc[j, "seed"]:
                same_seed.append(item)
            else:
                cross.append(item)
    primary_index = [i for i, flag in enumerate(frame["primary_member"]) if flag]
    if len(primary_index) >= 2:
        primary_values = [
            procrustes[i, j]
            for a, i in enumerate(primary_index)
            for j in primary_index[a + 1 :]
        ]
    else:
        primary_values = []
    diversity = {
        "n_candidates": int(len(frame)),
        "native_min": minimum,
        "native_max": float(frame["native"].max()),
        "primary_members": len(primary),
        "primary_is_singleton": len(primary) == 1,
        "primary_is_unrestricted": len(primary) == len(frame),
        "cutoff_members": len(cutoff),
        "mean_procrustes_same_weight": float(np.mean(same_weight)),
        "mean_procrustes_same_seed_different_weight": float(np.mean(same_seed)),
        "mean_procrustes_cross": float(np.mean(cross)),
        "mean_procrustes_primary": float(np.mean(primary_values)) if primary_values else None,
        "mean_overlap_all": float(overlap[np.triu_indices(len(frame), 1)].mean()),
        "mean_distance_disagreement_all": float(distance[np.triu_indices(len(frame), 1)].mean()),
        "mean_overlap_primary": (
            float(np.mean([
                overlap[i, j]
                for a, i in enumerate(primary_index)
                for j in primary_index[a + 1 :]
            ]))
            if primary_values
            else None
        ),
    }
    (work / "diversity_summary.json").write_text(json.dumps(diversity, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for seed, group in frame.groupby("seed"):
        ax.plot(group["weight"], group["native"], marker="o", label=f"seed {seed}")
    ax.axhline(minimum, color="black", linewidth=0.8, label="minimum")
    ax.axhline(minimum + PRIMARY * max(abs(minimum), 1e-8), color="black", linestyle="--", linewidth=0.8, label="epsilon 0.05")
    ax.set_xscale("symlog", linthresh=0.005)
    ax.set_xlabel("PCA alignment weight")
    ax.set_ylabel("terminal native loss")
    ax.set_title("Swiss roll, n=400, common pair set from seed 0")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "native_loss_plateau.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    multi = count_frame[count_frame["rule"] == "multiplicative"]
    ax.bar(multi["tolerance"], multi["members"], color="#4c78a8")
    ax.set_xlabel("multiplicative epsilon")
    ax.set_ylabel("members in the fixed pool of 24")
    ax.set_title("Diagnostic membership counts")
    fig.tight_layout()
    fig.savefig(HERE / "membership_counts.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    image = ax.imshow(procrustes, cmap="viridis")
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_title("Pairwise Procrustes disagreement")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(HERE / "procrustes_diversity.png", dpi=140)
    plt.close(fig)
    print(json.dumps(diversity, indent=2))
    print(frame[["weight", "seed", "native", "gap", "primary_member", "sun_cutoff"]].to_string(index=False))


if __name__ == "__main__":
    main()
