"""DASCOT baseline: route a CX+T circuit and emit a rushhour/v2 artifact.

DASCOT (Molavi et al. 2025, arXiv:2311.18042) is a dependency-aware mapping +
routing compiler for the SCMR problem. Its frontend treats Cliffords as free and
routes CX, T, and Tdg over a fixed surface-code patch grid. The solver is
vendored in-process from wisq (see `external/dascot/NOTICE.md`) — no `wisq` CLI, no JDK —
and `compile_dascot` lifts its native result straight into a rushhour/v2 artifact
for `rushhour score`.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "external"))
import dascot as _dascot  # noqa: E402  (vendored; see external/dascot/NOTICE.md)
from . import _rushhour_artifact as art


_VALID_LAYOUTS = ("square_sparse_layout", "compact_layout")


# --------------------------------------------------------------------- #
# Lift: DASCOT result -> rushhour/v2 ops                                #
# --------------------------------------------------------------------- #

def _magic_for_path(path_locs: list[int], magic_set: set[int], width: int) -> int:
    """The magic-factory cell DASCOT used for a T merge: the magic-set cell
    adjacent to the path's far end, or anywhere along the path."""
    end = path_locs[-1]
    for cand in (end - 1, end + 1):
        if cand in magic_set and cand // width == end // width:
            return cand
    for loc in reversed(path_locs):
        for nb in (loc - 1, loc + 1, loc - width, loc + width):
            if nb in magic_set:
                return nb
    msg = f"no magic cell adjacent to DASCOT T path ending at {end}"
    raise ValueError(msg)


def lift(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Translate a DASCOT scmr-mode JSON payload into rushhour/v2 physical ops."""
    arch_dict = result["arch"]
    width = int(arch_dict["width"])
    magic_set = {int(c) for c in arch_dict.get("magic_states") or []}
    qmap = {int(k): int(v) for k, v in result["map"].items()}

    def cell(loc: int) -> dict[str, int]:
        return art.patch(loc % width, loc // width)

    ops: list[dict[str, Any]] = []
    for q in sorted(qmap):
        ops.append(art.alloc(q, cell(qmap[q]), rotation="XZ"))

    for step in result["steps"]:
        for gate in step:
            op = gate["op"]
            qubits = gate["qubits"]
            path_locs = list(gate.get("path") or [])
            if op == "cx":
                control_loc = qmap[int(qubits[0])]
                target_loc = qmap[int(qubits[1])]
                path = [cell(loc) for loc in path_locs
                        if loc not in {control_loc, target_loc}]
                ops.append(art.cnot(
                    cell(control_loc), cell(target_loc), path,
                ))
            elif op in ("t", "tdg"):
                target_loc = qmap[int(qubits[0])]
                magic = _magic_for_path(path_locs, magic_set, width)
                path = [cell(loc) for loc in path_locs
                        if loc not in {target_loc, magic}]
                ops.append(art.cultivate_magic(cell(magic)))
                ops.append(art.t_gate(
                    cell(target_loc), cell(magic), path, adjoint=(op == "tdg"),
                ))
                # Worst-case-reserved Y-basis correction that closes the T
                # teleportation: holds and measures out the consumed magic patch,
                # matching rushhour's post-T model (and freeing the patch for reuse).
                ops.append(art.measure_y(cell(magic)))
            else:
                msg = f"unexpected DASCOT gate op {op!r} (only cx/t/tdg routed)"
                raise ValueError(msg)
    return ops


# --------------------------------------------------------------------- #
# QASM frontend: read the input circuit into rushhour/v2 logical ops    #
# --------------------------------------------------------------------- #

_GATE_RE = re.compile(r"^\s*(cx|h|s|sdg|t|tdg|x|z|y)\s+([^;]+);")
_CX_RE = re.compile(r"^\s*cx\s+([^,]+),\s*([^;]+);")
_QREG_RE = re.compile(r"^\s*qreg\s+(\w+)\s*\[(\d+)\]\s*;")
_QUBIT_RE = re.compile(r"(\w+)\s*\[\s*(\d+)\s*\]")


def _qubit_id(token: str, offsets: dict[str, int]) -> int | None:
    m = _QUBIT_RE.match(token)
    if not m:
        return None
    name, idx = m.group(1), int(m.group(2))
    base = offsets.get(name)
    return None if base is None else base + idx


def _parse_qasm(path: Path) -> tuple[int, list[dict[str, Any]]]:
    """Parse a Clifford+T QASM file into (num_qubits, [logical_op_dict, ...])."""
    offsets: dict[str, int] = {}
    next_offset = 0
    ops: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"//.*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    for raw in text.split(";"):
        line = raw.strip() + ";"
        m = _QREG_RE.match(line)
        if m:
            offsets[m.group(1)] = next_offset
            next_offset += int(m.group(2))
            continue
        m = _CX_RE.match(line)
        if m:
            c = _qubit_id(m.group(1).strip(), offsets)
            t = _qubit_id(m.group(2).strip(), offsets)
            if c is not None and t is not None:
                ops.append(art.logical_cnot(c, t))
            continue
        m = _GATE_RE.match(line)
        if not m:
            continue
        gate = m.group(1)
        qid = _qubit_id(m.group(2).strip(), offsets)
        if qid is None:
            continue
        if gate == "h":
            ops.append(art.logical_h(qid))
        elif gate == "x":
            ops.append(art.logical_x(qid))
        elif gate == "z":
            ops.append(art.logical_z(qid))
        elif gate == "s":
            ops.append(art.logical_s(qid))
        elif gate == "sdg":
            ops.append(art.logical_s(qid, adjoint=True))
        elif gate == "t":
            ops.append(art.logical_t(qid))
        elif gate == "tdg":
            ops.append(art.logical_t(qid, adjoint=True))
    return next_offset, ops


def _strip_to_cx_t(qasm_text: str) -> str:
    """Drop H/S/Sdg/X/Z/Y lines; DASCOT routes only CX/T/Tdg."""
    out: list[str] = []
    for raw in qasm_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            out.append(raw)
            continue
        if _CX_RE.match(line + ";" if not line.endswith(";") else line):
            out.append(raw); continue
        m = _GATE_RE.match(line + ";" if not line.endswith(";") else line)
        if m:
            if m.group(1) in ("cx", "t", "tdg"):
                out.append(raw)
            # else: drop
            continue
        out.append(raw)
    return "\n".join(out)


# --------------------------------------------------------------------- #
# Public entry point                                                    #
# --------------------------------------------------------------------- #

def compile_dascot(
    qasm_path: Path | str,
    out_path: Path | str,
    *,
    architecture: str = "square_sparse_layout",
    timeout: int = 120,
    seed: int = 0,
    mode: str = "full",
) -> dict[str, Any]:
    """Compile `qasm_path` with DASCOT (scmr-mode); write a rushhour/v2 artifact.

    `seed` makes DASCOT's randomized router reproducible; `mode` is the routing
    effort (`full` / `limited` / `randroute`) — see `dascot.route`.
    """
    qasm_path = Path(qasm_path)
    out_path = Path(out_path)
    if architecture not in _VALID_LAYOUTS:
        msg = f"unknown DASCOT layout {architecture!r}; expected one of {_VALID_LAYOUTS}"
        raise ValueError(msg)

    stripped_text = _strip_to_cx_t(qasm_path.read_text(encoding="utf-8"))
    with tempfile.NamedTemporaryFile("w", suffix=".qasm", delete=False) as fh:
        fh.write(stripped_text)
        tmp_qasm = Path(fh.name)
    try:
        # `circuit` field reflects what DASCOT actually saw + routed
        # (Cliffords stripped) so the artifact certifies cleanly.
        num_qubits, logical_ops = _parse_qasm(tmp_qasm)
        result = _dascot.route(tmp_qasm, architecture, timeout, seed=seed, mode=mode)
    finally:
        tmp_qasm.unlink(missing_ok=True)

    physical_ops = lift(result)
    arch_dict = result["arch"]
    meta = {
        "dascot_architecture": architecture,
        "dascot_mode": mode,
        "dascot_layout_width": int(arch_dict["width"]),
        "dascot_layout_height": int(arch_dict["height"]),
        "dascot_num_steps": len(result["steps"]),
        "dascot_num_qubits": num_qubits,
        "dascot_seed": seed,
    }
    art.write_artifact(
        out_path,
        num_qubits=num_qubits,
        circuit_ops=logical_ops,
        physical_ops=physical_ops,
        meta=meta,
    )
    return {
        "artifact": str(out_path),
        "dascot_num_steps": meta["dascot_num_steps"],
        "dascot_layout": (meta["dascot_layout_width"], meta["dascot_layout_height"]),
        "num_qubits": num_qubits,
        "n_t": sum(1 for op in logical_ops if op["op"] == "t"),
        "n_cx": sum(1 for op in logical_ops if op["op"] == "cnot"),
    }
