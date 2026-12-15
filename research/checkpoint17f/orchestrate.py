"""Run the frozen 17F stages. Finished CSV outputs are left in place."""

from __future__ import annotations

import subprocess
import sys

from common import HERE, PYTHON, WORK, assert_protocol_committed, log


STAGES = [
    "unify.py",
    "geometry.py",
    "sun_graphs.py",
    "infonce_stability.py",
    "inclusion.py",
    "loo.py",
    "hetero.py",
    "figures.py",
]


def main() -> None:
    assert_protocol_committed()
    selected = sys.argv[1:] or STAGES
    for name in selected:
        marker = WORK / "stages" / f"{name}.done"
        if marker.exists() and name != "figures.py":
            log(f"skip {name}")
            continue
        log(f"start {name}")
        completed = subprocess.run([PYTHON, str(HERE / name)], cwd=HERE)
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("done\n")
        log(f"done {name}")


if __name__ == "__main__":
    main()
