"""Collect runtime, peak memory, warnings, and iteration-cap records.

Python aggregators share one process, so VmHWM is that process high-water mark
and is not a per-method allocation. R records are the driver process. Sun
refits store per-seed wall time and do not store a memory high-water mark.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

HERE = Path("/agent/repos/RashomonConsensusDR/research/checkpoint17d")


def parse_txt(path: Path) -> dict:
    item = {"method": path.parents[1].name, "subset": path.parent.name, "source": "record.txt"}
    for line in path.read_text().splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            continue
        key, value = parts
        if key == "seconds":
            item["seconds"] = float(value)
        elif key == "warnings":
            item["warnings"] = int(value)
        elif key == "cap":
            item["hit_iteration_cap"] = value.strip() in {"TRUE", "True", "true"}
        elif key == "niter":
            item["niter"] = value
        elif key == "cells_at_cap":
            item["cells_at_cap"] = value
        elif key == "peak":
            match = re.search(r"(\d+)", value)
            if match:
                item["peak_memory_kb"] = int(match.group(1))
                item["memory_note"] = "R driver VmHWM; workers are separate processes"
    return item


def parse_json(path: Path) -> dict:
    payload = json.loads(path.read_text())
    item = {
        "method": path.parents[1].name,
        "subset": path.parent.name,
        "source": "record.json",
        "status": payload.get("status"),
        "runtime_included": payload.get("runtime_included", True),
    }
    seconds = payload.get("seconds")
    if isinstance(seconds, dict):
        item["seconds"] = sum(float(value) for value in seconds.values())
        item["memory_note"] = "per-seed wall time summed; peak memory was not recorded"
    elif seconds is not None:
        item["seconds"] = float(seconds)
        if "peak_memory_kb" in payload:
            item["peak_memory_kb"] = payload["peak_memory_kb"]
            item["memory_note"] = "shared Python process VmHWM, not a per-method allocation"
    info = payload.get("info") or {}
    if "converged" in info:
        item["converged"] = info["converged"]
        item["niter"] = info.get("iterations")
    if "components" in info:
        item["graph_components"] = info["components"]
        item["isolated_points"] = info["isolated_points"]
    return item


def main() -> None:
    outputs = HERE / "work" / "outputs"
    rows = []
    seen = set()
    for path in sorted(outputs.glob("*/*/record.txt")):
        item = parse_txt(path)
        seen.add((item["method"], item["subset"]))
        rows.append(item)
    for path in sorted(outputs.glob("*/*/record.json")):
        key = (path.parents[1].name, path.parent.name)
        if key in seen:
            continue
        rows.append(parse_json(path))
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / "work" / "cost_records.csv", index=False)
    counted = frame[frame["runtime_included"].fillna(True).astype(bool)]
    print(counted.groupby("method")["seconds"].agg(["count", "sum", "median"]).round(2).to_string())


if __name__ == "__main__":
    main()
