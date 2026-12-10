"""Exact checks for Checkpoint 15. No dimension-reduction training.

Run from the repository root:

    PYTHONPATH=redr python redr/scripts/check_geometric_uncertainty.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "redr"))

from redr.geometric_uncertainty import (  # noqa: E402
    appendix_algorithm2,
    distance_lipschitz_increment,
    literal_equation5,
    necessary_directed,
    possible_directed,
    published_code_score,
    retained_indices,
)

OUT = ROOT / "results" / "checkpoint15" / "uncertainty"


def _line(*positions: float) -> np.ndarray:
    return np.column_stack([np.asarray(positions, dtype=float), np.zeros(len(positions))])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    embeddings = [
        _line(0, 1, 3, 6),
        _line(0, 1.1, 3.1, 6),
        _line(0, 5, 1, 6),
        _line(0, 2, 2.2, 10),
    ]
    losses = np.array([1.0, 1.02, 1.08, 1.25])
    rows = []
    for epsilon in (0.0, 0.02, 0.08, 0.25, float("inf")):
        index = retained_indices(losses, epsilon)
        kept = [embeddings[i] for i in index]
        rows.append(
            {
                "epsilon": None if not np.isfinite(epsilon) else epsilon,
                "n_retained": int(len(index)),
                "n_necessary_directed": len(necessary_directed(kept, k=1)),
                "n_possible_directed": len(possible_directed(kept, k=1)),
            }
        )

    calibration = [
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 3.0], [5.0, 0.0]]),
        np.array([[0.0, 0.0], [1.2, 0.0], [0.0, 3.2], [4.0, 0.0]]),
    ]
    test = [
        np.array([[0.0, 0.0], [0.5, 0.0], [0.0, 10.0], [2.0, 0.0]]),
        np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 1.0], [2.5, 0.0]]),
    ]
    edges = np.array([[0, 1], [0, 2], [0, 3]])
    equation = literal_equation5(calibration, test, edges)
    appendix = appendix_algorithm2(calibration, test, edges)
    code = published_code_score(calibration + test, edges)
    payload = {
        "epsilon_chain": rows,
        "equation5": equation.tolist(),
        "appendix_algorithm2": appendix.tolist(),
        "published_code": code.tolist(),
        "equation5_argmin": int(np.argmin(equation)),
        "appendix_argmin": int(np.argmin(appendix)),
        "published_argmin": int(np.argmin(code)),
        "lipschitz_width_at_radius_0.05": 2.0 * distance_lipschitz_increment(0.05),
    }
    (OUT / "examples.json").write_text(json.dumps(payload, indent=2) + "\n")

    finite = [row for row in rows if row["epsilon"] is not None]
    figure, axis = plt.subplots(figsize=(4.6, 3.2), constrained_layout=True)
    xs = [row["epsilon"] for row in finite]
    axis.step(xs, [row["n_necessary_directed"] for row in finite], where="post", color="#0072B2", label="necessary edges")
    axis.step(xs, [row["n_possible_directed"] for row in finite], where="post", color="#D55E00", label="possible edges")
    axis.plot(xs, [row["n_necessary_directed"] for row in finite], linestyle="none", marker="o", color="#0072B2")
    axis.plot(xs, [row["n_possible_directed"] for row in finite], linestyle="none", marker="o", color="#D55E00")
    axis.set_xlabel("Epsilon")
    axis.set_ylabel("Directed 1-NN edges")
    axis.set_title("Four embeddings, one fixed loss list")
    axis.legend(frameon=False)
    figure.savefig(OUT / "epsilon_edge_counts.pdf")
    figure.savefig(OUT / "epsilon_edge_counts.png", dpi=200)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
