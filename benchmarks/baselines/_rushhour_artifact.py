"""Write rushhour/v2 JSON artifacts from Python.

The Rust crate's ProgramArtifact has a fixed JSON schema (serde-tagged
enum for ops, named-struct for Circuit, named-struct for PhysicalQubit).
This module mirrors that schema so external compilers can emit artifacts
that ``rushhour score`` will load.

Schema (rushhour/v2):

    {
      "format": "rushhour/v2",
      "circuit": {
        "num_qubits": int,
        "ops": [
          {"op": "cnot", "control": int, "target": int},
          {"op": "t",    "qubit":   int, "adjoint": bool},
          {"op": "s",    "qubit":   int, "adjoint": bool},
          {"op": "h",    "qubit":   int},
          {"op": "x",    "qubit":   int},
          {"op": "z",    "qubit":   int}
        ]
      },
      "ops": [
        {"op": "alloc",          "qubit": int, "patch": {x,y}, "rotation": "XZ"|"ZX"},
        {"op": "free",           "patch": {x,y}},
        {"op": "h"/"x"/"z",      "patch": {x,y}},
        {"op": "cultivate_magic","patch": {x,y}},
        {"op": "prepare_y",      "patch": {x,y}},
        {"op": "measure_y",      "patch": {x,y}},
        {"op": "move",           "source": {x,y}, "dest": {x,y}, "path": [{x,y}]},
        {"op": "reconfigure",    "moves":  [[{x,y}, "N|S|E|W|Ne|Nw|Se|Sw"]]},
        {"op": "cnot",           "control": {x,y}, "target": {x,y},
                                 "path": [{x,y}]},
        {"op": "t",              "target": {x,y}, "magic":   {x,y},
                                 "path": [{x,y}], "adjoint": bool},
        {"op": "s",              "target": {x,y}, "y_patch": {x,y},
                                 "path": [{x,y}], "adjoint": bool}
      ],
      "meta": { ... free-form ... }
    }

Coordinate convention: PhysicalQubit (x, y) where +x is east, +y is north.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

FORMAT = "rushhour/v2"


def patch(x: int, y: int) -> dict[str, int]:
    return {"x": int(x), "y": int(y)}


# ---------- physical ops ----------

def alloc(qubit: int, p: dict, rotation: str = "XZ") -> dict[str, Any]:
    return {"op": "alloc", "qubit": int(qubit), "patch": p, "rotation": rotation}


def free(p: dict) -> dict[str, Any]:
    return {"op": "free", "patch": p}


def h(p: dict) -> dict[str, Any]:
    return {"op": "h", "patch": p}


def x(p: dict) -> dict[str, Any]:
    return {"op": "x", "patch": p}


def z(p: dict) -> dict[str, Any]:
    return {"op": "z", "patch": p}


def cultivate_magic(p: dict) -> dict[str, Any]:
    return {"op": "cultivate_magic", "patch": p}


def prepare_y(p: dict) -> dict[str, Any]:
    return {"op": "prepare_y", "patch": p}


def measure_y(p: dict) -> dict[str, Any]:
    return {"op": "measure_y", "patch": p}


def move(source: dict, dest: dict, path: Iterable[dict]) -> dict[str, Any]:
    return {"op": "move", "source": source, "dest": dest, "path": list(path)}


def reconfigure(moves: Iterable[tuple[dict, str]]) -> dict[str, Any]:
    """`moves` is `[(patch, "N|S|E|W|Ne|Nw|Se|Sw"), ...]`."""
    return {"op": "reconfigure", "moves": [[p, d] for p, d in moves]}


def cnot(control: dict, target: dict, path: Iterable[dict]) -> dict[str, Any]:
    return {"op": "cnot", "control": control, "target": target, "path": list(path)}


def t_gate(target: dict, magic: dict, path: Iterable[dict], adjoint: bool = False) -> dict[str, Any]:
    return {
        "op": "t",
        "target": target,
        "magic": magic,
        "path": list(path),
        "adjoint": bool(adjoint),
    }


def s_gate(target: dict, y_patch: dict, path: Iterable[dict], adjoint: bool = False) -> dict[str, Any]:
    return {
        "op": "s",
        "target": target,
        "y_patch": y_patch,
        "path": list(path),
        "adjoint": bool(adjoint),
    }


# ---------- logical ops (for the circuit field) ----------

def logical_cnot(control: int, target: int) -> dict[str, Any]:
    return {"op": "cnot", "control": int(control), "target": int(target)}


def logical_t(qubit: int, adjoint: bool = False) -> dict[str, Any]:
    return {"op": "t", "qubit": int(qubit), "adjoint": bool(adjoint)}


def logical_s(qubit: int, adjoint: bool = False) -> dict[str, Any]:
    return {"op": "s", "qubit": int(qubit), "adjoint": bool(adjoint)}


def logical_h(qubit: int) -> dict[str, Any]:
    return {"op": "h", "qubit": int(qubit)}


def logical_x(qubit: int) -> dict[str, Any]:
    return {"op": "x", "qubit": int(qubit)}


def logical_z(qubit: int) -> dict[str, Any]:
    return {"op": "z", "qubit": int(qubit)}


# ---------- save ----------

def write_artifact(
    path: Path | str,
    *,
    num_qubits: int,
    circuit_ops: list[dict[str, Any]],
    physical_ops: list[dict[str, Any]],
    meta: dict[str, Any] | None = None,
) -> Path:
    """Write a rushhour/v2 JSON artifact atomically (tmp + rename)."""
    artifact = {
        "format": FORMAT,
        "circuit": {"num_qubits": int(num_qubits), "ops": list(circuit_ops)},
        "ops": list(physical_ops),
        "meta": dict(meta) if meta else {},
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(suffix=".json.tmp", dir=str(out.parent))
    tmp = Path(tmp_str)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(artifact, fh, separators=(",", ":"))
    tmp.replace(out)
    return out
