"""Amaro SCMR baseline: invoke run-scmr and lift its routing into a rushhour/v2 artifact.

SCMR's native cost is routing-layer depth (every CX or T is one step;
magic states are assumed free and always available at fixed factory
cells). The rushhour/v2 model charges a continuous ASAP makespan where
a CX merge costs 2.0, a T costs 1.0, and each T's magic must be
explicitly cultivated (CultivateMagic, 2.0) on a real factory patch
that contends for space and time.

To compare faithfully we translate SCMR's static placement and per-gate
routing into Alloc / CNOT / CultivateMagic + T + MeasureY ops on the same IR every
other compiler in the harness uses, then let `rushhour score` apply the
same FLASQ pipeline to both compilers' artifacts.

SCMR's frontend treats Cliffords as free, so its solution only routes
CX and T. The lifted artifact therefore omits H/S/X/Z physical ops; the
input circuit (cx / t / tdg only) is recorded verbatim in the artifact's
`circuit` field. `rushhour certify` is meaningless for this baseline.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from . import _rushhour_artifact as art

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_BIN = (
    _REPO_ROOT / "external" / "qmr-compiler-generator" / "target" / "release" / "run-scmr"
)
_VALID_LAYOUTS = ("compact", "square_sparse")
_VALID_MODES = ("--onepass", "--parallel")


# --------------------------------------------------------------------- #
# Run-scmr discovery + invocation                                       #
# --------------------------------------------------------------------- #

def _binary() -> Path:
    override = os.environ.get("RUN_SCMR_BIN")
    return Path(override) if override else _DEFAULT_BIN


def _run_scmr(qasm_path: Path, layout: str, mode: str, timeout: int) -> dict[str, Any]:
    binary = _binary()
    if not binary.exists():
        msg = (
            f"run-scmr binary not found at {binary}. Build it with "
            "`cargo build --release --bin run-scmr` in external/qmr-compiler-generator, "
            "or set RUN_SCMR_BIN."
        )
        raise FileNotFoundError(msg)
    # run-scmr uses rayon; the parallel runners cap each compile's address space
    # (RLIMIT_AS), and rayon's default one-thread-per-core pool (e.g. 192 threads)
    # blows that virtual cap at startup — a cryptic "global thread pool has not
    # been initialized" panic. Bound the pool (and glibc's per-thread arenas) so it
    # fits; the runner's own `--jobs` is the real parallelism. Both env vars are
    # `setdefault`, so an explicit override still wins.
    env = {**os.environ}
    env.setdefault("RAYON_NUM_THREADS", "4")
    env.setdefault("MALLOC_ARENA_MAX", "2")
    completed = subprocess.run(  # noqa: S603
        [str(binary), str(qasm_path), layout, mode],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout + 30,
        env=env,
    )
    if completed.returncode != 0:
        msg = f"run-scmr failed (exit {completed.returncode}): {completed.stderr.strip()}"
        raise RuntimeError(msg)
    return json.loads(completed.stdout)


# --------------------------------------------------------------------- #
# SCMR layouts (ports of compact_layout / square_sparse_layout from     #
# external/qmr-compiler-generator/builtin/src/scmr.rs)                  #
# --------------------------------------------------------------------- #

def _perimeter_ring(width: int, height: int) -> list[int]:
    """Clockwise perimeter cell ring: top -> right -> bottom -> left."""
    top = list(range(width))
    right = [i * width + width - 1 for i in range(1, height)]
    bottom = [i + width * (height - 1) for i in range(width - 2, -1, -1)]
    left = [i * width for i in range(height - 2, 0, -1)]
    return [*top, *right, *bottom, *left]


def _magic_from_perimeter(width: int, height: int) -> set[int]:
    ring = _perimeter_ring(width, height)
    return {ring[i] for i in range(1, len(ring), 2)}


def _compact_layout(n: int) -> tuple[int, int, set[int]]:
    width = 2 * math.ceil(n / 2) + 1
    height = 5
    return width, height, _magic_from_perimeter(width, height)


def _square_sparse_layout(n: int) -> tuple[int, int, set[int]]:
    width = 2 * math.ceil(math.sqrt(n)) + 3
    height = width
    return width, height, _magic_from_perimeter(width, height)


def layout(architecture: str, num_qubits: int) -> tuple[int, int, set[int]]:
    """Return (width, height, magic_cells) for the chosen SCMR layout."""
    if architecture == "compact":
        return _compact_layout(num_qubits)
    if architecture == "square_sparse":
        return _square_sparse_layout(num_qubits)
    msg = f"unknown SCMR layout {architecture!r}; expected one of {_VALID_LAYOUTS}"
    raise ValueError(msg)


# --------------------------------------------------------------------- #
# Lift: SCMR CompilerResult JSON -> rushhour/v2 ops                     #
# --------------------------------------------------------------------- #

def _op_kind(gate: dict[str, Any]) -> str:
    op = gate["operation"]
    return op if isinstance(op, str) else next(iter(op))


def _magic_for_path(path_locs: list[int], magic_set: set[int], width: int) -> int:
    """Factory cell SCMR routed a T to: a magic cell adjacent to the path end."""
    end = path_locs[-1]
    for cand in (end - 1, end + 1):
        if cand in magic_set and cand // width == end // width:
            return cand
    for loc in reversed(path_locs):
        for nb in (loc - 1, loc + 1, loc - width, loc + width):
            if nb in magic_set:
                return nb
    msg = f"no magic cell adjacent to SCMR T path ending at {end}"
    raise ValueError(msg)


def lift(result: dict[str, Any], width: int, magic_set: set[int]) -> list[dict[str, Any]]:
    """Translate an SCMR CompilerResult into rushhour/v2 physical ops."""
    steps = result["steps"]

    def cell(loc: int) -> dict[str, int]:
        return art.patch(loc % width, loc // width)

    qmap = next((s["map"] for s in steps if s.get("map")), {})
    ops: list[dict[str, Any]] = []
    for q_str, loc in sorted(qmap.items(), key=lambda kv: int(kv[0])):
        ops.append(art.alloc(int(q_str), cell(int(loc)), rotation="XZ"))

    for step in steps:
        for ig in step["implemented_gates"]:
            gate = ig["gate"]
            path_locs: list[int] = ig["implementation"]["path"]
            kind = _op_kind(gate)
            if kind == "CX":
                control, target = (qmap[str(q)] for q in gate["qubits"])
                path = [cell(loc) for loc in path_locs if loc not in {control, target}]
                ops.append(art.cnot(cell(control), cell(target), path))
            elif kind == "T":
                target = qmap[str(gate["qubits"][0])]
                magic = _magic_for_path(path_locs, magic_set, width)
                path = [cell(loc) for loc in path_locs if loc not in {target, magic}]
                adjoint = bool(gate.get("adjoint", False))
                ops.append(art.cultivate_magic(cell(magic)))
                ops.append(art.t_gate(cell(target), cell(magic), path, adjoint=adjoint))
                # Worst-case-reserved Y-basis correction that closes the T
                # teleportation: holds and measures out the consumed magic patch,
                # matching rushhour's post-T model (and freeing the patch for reuse).
                ops.append(art.measure_y(cell(magic)))
            else:
                msg = f"unexpected SCMR gate kind {kind!r}"
                raise ValueError(msg)
    return ops


# --------------------------------------------------------------------- #
# QASM frontend: read the input circuit into rushhour/v2 logical ops    #
# --------------------------------------------------------------------- #

_GATE_RE = re.compile(r"^\s*(cx|h|s|sdg|t|tdg|x|z|y)\s+([^;]+);")
_CX_RE = re.compile(r"^\s*cx\s+([^,]+),\s*([^;]+);")
_QREG_RE = re.compile(r"^\s*qreg\s+(\w+)\s*\[(\d+)\]\s*;")
_QUBIT_RE = re.compile(r"(\w+)\s*\[\s*(\d+)\s*\]")


def _parse_qasm(path: Path) -> tuple[int, list[dict[str, Any]]]:
    """Parse a Clifford+T QASM file into (num_qubits, [logical_op_dict, ...]).

    Accepted gate set matches SCMR's frontend: cx, h, s, sdg, t, tdg, x, z.
    Anything else (rz, ccx, barrier, measure, reset) is dropped silently —
    the caller should pre-decompose if those need to be honored.
    """
    offsets: dict[str, int] = {}
    next_offset = 0
    ops: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8")
    # Drop comments + flatten so the regexes see one logical line per gate.
    text = re.sub(r"//.*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    for raw in text.split(";"):
        line = raw.strip() + ";"
        m = _QREG_RE.match(line)
        if m:
            name, size = m.group(1), int(m.group(2))
            offsets[name] = next_offset
            next_offset += size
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


def _qubit_id(token: str, offsets: dict[str, int]) -> int | None:
    m = _QUBIT_RE.match(token)
    if not m:
        return None
    name, idx = m.group(1), int(m.group(2))
    base = offsets.get(name)
    return None if base is None else base + idx


# --------------------------------------------------------------------- #
# Public entry point                                                    #
# --------------------------------------------------------------------- #

def compile_scmr(
    qasm_path: Path | str,
    out_path: Path | str,
    *,
    architecture: str = "square_sparse",
    mode: str = "--parallel",
    timeout: int = 120,
) -> dict[str, Any]:
    """Compile `qasm_path` with SCMR; write a rushhour/v2 artifact at `out_path`.

    Returns a small metrics dict (SCMR's native num_steps, the layout
    dimensions, and the artifact path) for the caller to log.
    """
    qasm_path = Path(qasm_path)
    out_path = Path(out_path)
    if architecture not in _VALID_LAYOUTS:
        msg = f"unknown SCMR layout {architecture!r}; expected one of {_VALID_LAYOUTS}"
        raise ValueError(msg)
    if mode not in _VALID_MODES:
        msg = f"unknown SCMR mode {mode!r}; expected one of {_VALID_MODES}"
        raise ValueError(msg)

    num_qubits, logical_ops = _parse_qasm(qasm_path)
    width, height, magic_set = layout(architecture, num_qubits)

    with tempfile.NamedTemporaryFile("w", suffix=".qasm", encoding="utf-8", delete=False) as fh:
        fh.write(qasm_path.read_text(encoding="utf-8"))
        tmp_qasm = Path(fh.name)
    try:
        result = _run_scmr(tmp_qasm, architecture, mode, timeout)
    finally:
        tmp_qasm.unlink(missing_ok=True)

    physical_ops = lift(result, width, magic_set)
    meta = {
        "scmr_architecture": architecture,
        "scmr_mode": mode,
        "scmr_layout_width": width,
        "scmr_layout_height": height,
        "scmr_routing_depth": int(result.get("num_steps", len(result["steps"]))),
        "scmr_num_qubits": num_qubits,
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
        "scmr_routing_depth": meta["scmr_routing_depth"],
        "scmr_layout": (width, height),
        "num_qubits": num_qubits,
        "n_t": sum(1 for op in logical_ops if op["op"] == "t"),
        "n_cx": sum(1 for op in logical_ops if op["op"] == "cnot"),
    }
