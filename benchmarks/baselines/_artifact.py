"""Shared protocol for compiler artifact persistence.

Each baseline module exports:

    measure(circuit, *, artifact_path: Path, ...) -> dict
        Runs the compiler and writes a raw artifact at
        ``<artifact_path>.<baseline-suffix>`` (the baseline picks the
        suffix). Returns its metric dict, including:
          - ``artifact``: absolute path to the written file
          - scalar metrics for the sweep CSV

    extract(artifact_path: Path | str) -> dict
        Reads a previously-written artifact and re-derives any metric
        we care about. New metrics (e.g. new per-slice series, ratios)
        are added here without rerunning the compiler.

This keeps the sweep cheap to re-mine: rerun once to populate
artifacts, then ``benchmarks.extract`` walks them for whatever metric
is interesting now.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(path)
    return path


def write_pickle(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f)
    tmp.replace(path)
    return path


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_pickle(path: Path | str) -> Any:
    with Path(path).open("rb") as f:
        return pickle.load(f)  # noqa: S301 - trusted local benchmark artifact
