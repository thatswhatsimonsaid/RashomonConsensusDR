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
    paths = sorted(
        path for path in work.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS"
    )
    lines = [f"{digest(path)}  {path.relative_to(work)}" for path in paths]
    (work / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} files")


if __name__ == "__main__":
    main()
