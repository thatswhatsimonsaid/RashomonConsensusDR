"""Content hashes for the candidate pool and the derived embeddings."""

from __future__ import annotations

import hashlib
from pathlib import Path

HERE = Path("/agent/repos/RashomonConsensusDR/research/checkpoint17c")


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    hasher.update(path.read_bytes())
    return hasher.hexdigest()


def main() -> None:
    work = HERE / "work"
    paths = []
    for pattern in (
        "X.csv",
        "latent_t_height.csv",
        "observed_xyz.csv",
        "pca_alignment_target.npy",
        "evaluation_triplets.npy",
        "candidate_losses.csv",
        "membership_counts.csv",
        "primary_members.txt",
        "cutoff_members.txt",
        "generated_pairs/*.npy",
        "embeddings/swiss400/pacmap/pca/*.npy",
        "large_NN_graphs/*.npy",
        "refits/*/*.npy",
        "consensus/*.csv",
        "evaluation.csv",
    ):
        paths.extend(sorted(work.glob(pattern)))
    lines = [f"{digest(path)}  {path.relative_to(work)}" for path in paths]
    (work / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} files")


if __name__ == "__main__":
    main()
