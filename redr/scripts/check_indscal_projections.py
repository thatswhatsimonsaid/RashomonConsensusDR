"""Ask the installed CoMDS solver whether axial projections are recovered.

Two deterministic 5 by 4 grids. No latent coordinate is passed to coMDS.

Complementary inputs are the exact projections (u, 0) and (0, v).
Shared inputs are two copies of (u, 0).

The population INDSCAL stress of the true grid is zero in the complementary
case. This script records whether SMACOF, started from the package default,
returns a group space whose distances rank like the full grid. It also records
the u-only embedding as the shared-distortion ceiling.

    R_LIBS_USER=$HOME/R/x86_64-pc-linux-gnu-library/4.3 \
        PYTHONPATH=redr python redr/scripts/check_indscal_projections.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "redr"))

from redr.metrics import distance_rank_correlation  # noqa: E402


OUT = REPO / "results" / "checkpoint13" / "indscal_check"
R_SOURCE = r"""
args <- commandArgs(trailingOnly = TRUE)
indir <- args[[1]]
outdir <- args[[2]]
library(coMDS)
read_view <- function(name) as.matrix(read.csv(file.path(indir, name), header = FALSE))
run_one <- function(views, label) {
  fit <- coMDS(embed_list = views, ndim = 2, constraint = "indscal",
               itmax = 300, eps = 1e-8, verbose = FALSE)
  write.csv(fit$gspace, file.path(outdir, paste0(label, "_gspace.csv")), row.names = FALSE)
  write.csv(fit$cweights, file.path(outdir, paste0(label, "_cweights.csv")), row.names = FALSE)
  write(fit$stress, file.path(outdir, paste0(label, "_stress.txt")))
  cat(label, "stress", fit$stress, "\n")
}
run_one(list(read_view("comp_u.csv"), read_view("comp_v.csv")), "complementary")
run_one(list(read_view("shared_a.csv"), read_view("shared_b.csv")), "shared")
"""


def _grid() -> np.ndarray:
    horizontal, vertical = np.meshgrid(np.linspace(-1.0, 1.0, 5), np.linspace(-1.0, 1.0, 4))
    return np.column_stack([horizontal.ravel(), vertical.ravel()])


def _write_views(truth: np.ndarray) -> None:
    u_only = np.column_stack([truth[:, 0], np.zeros(len(truth))])
    v_only = np.column_stack([np.zeros(len(truth)), truth[:, 1]])
    np.savetxt(OUT / "comp_u.csv", u_only, delimiter=",")
    np.savetxt(OUT / "comp_v.csv", v_only, delimiter=",")
    np.savetxt(OUT / "shared_a.csv", u_only, delimiter=",")
    np.savetxt(OUT / "shared_b.csv", u_only, delimiter=",")
    np.save(OUT / "truth.npy", truth)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    truth = _grid()
    _write_views(truth)
    env = os.environ.copy()
    env["R_LIBS_USER"] = os.path.expanduser("~/R/x86_64-pc-linux-gnu-library/4.3")
    script = OUT / "fit.R"
    script.write_text(R_SOURCE)
    completed = subprocess.run(
        ["Rscript", str(script), str(OUT), str(OUT)],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    (OUT / "rscript.log").write_text(completed.stdout + "\n" + completed.stderr)
    u_only = np.column_stack([truth[:, 0], np.zeros(len(truth))])
    summary = {
        "u_only_distance_rank_correlation": distance_rank_correlation(truth, u_only),
    }
    for label in ("complementary", "shared"):
        group = np.loadtxt(OUT / f"{label}_gspace.csv", delimiter=",", skiprows=1)
        weights = np.loadtxt(OUT / f"{label}_cweights.csv", delimiter=",", skiprows=1)
        centered = group - group.mean(axis=0)

        def _corr(column: np.ndarray, coordinate: np.ndarray) -> float:
            if float(np.std(column)) < 1e-6 or float(np.std(coordinate)) < 1e-6:
                return 0.0
            return float(np.corrcoef(column, coordinate)[0, 1])

        summary[label] = {
            "stress": float(np.loadtxt(OUT / f"{label}_stress.txt")),
            "distance_rank_correlation": distance_rank_correlation(truth, group),
            "cweights": np.atleast_2d(weights).tolist(),
            "axis_standard_deviation": centered.std(axis=0).tolist(),
            "axis_correlation_with_u": [_corr(centered[:, a], truth[:, 0]) for a in range(2)],
            "axis_correlation_with_v": [_corr(centered[:, a], truth[:, 1]) for a in range(2)],
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
