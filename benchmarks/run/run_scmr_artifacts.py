#!/usr/bin/env python3
"""Standalone SCMR baseline: compile a manifest's circuits and write artifacts.

Self-contained — depends only on ``_rushhour_artifact`` (the artifact writer,
in ``benchmarks/baselines/``) and the ``run-scmr`` compiler binary. Everything
else (layout, routing lift, parallelism) is inlined here.

    python benchmarks/run/run_scmr_artifacts.py <manifest.toml> <out_dir>

For each ``[[circuit]]`` in the manifest it runs the external SCMR compiler
(``run-scmr <qasm> <arch> <mode>``), parses its JSON routing, and lifts it into a
rushhour/v2 artifact ``<out_dir>/<name>.json``. SCMR is deterministic per mode, so
there is no seed sweep.

Each circuit gets a hard wall-clock budget (``--timeout``, default 1 h); a circuit
that does not finish in the budget is killed and **fails** (no artifact) — there is
no retry or partial-result harvest. ``--mode parallel`` is the paper's search (a
rayon simulated-annealing best-of pass); ``--mode onepass`` is a single fast pass.
Parallelism: run several *circuits* at once (``--jobs``), each run-scmr bounded to
``--threads`` rayon threads so total threads ≈ cores.

Inputs: the manifest's ``circuit_root`` (or ``$CIRCUIT_ROOT``) and ``[[circuit]]``
list. The compiler and this lift route only CX and T; the input circuit is
asserted to contain nothing else.
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "baselines"))  # for _rushhour_artifact
import _rushhour_artifact as art  # noqa: E402

REPO_ROOT = _HERE.parents[1]
_DEFAULT_BIN = REPO_ROOT / "external" / "qmr-compiler-generator" / "target" / "release" / "run-scmr"
_VALID_MODES = ("parallel", "onepass")


# --------------------------------------------------------------------- #
# Input circuit: qiskit parse + CX/T-only assertion + logical ops       #
# --------------------------------------------------------------------- #

def load_circuit(qasm_path: Path) -> tuple[int, list[dict]]:
    """(num_qubits, logical circuit ops), asserting a CX+T-only circuit."""
    from qiskit import qasm2

    qc = qasm2.load(str(qasm_path), custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    unsupported = set(qc.count_ops()) - {"cx", "t", "tdg"}
    if unsupported:
        msg = f"{qasm_path.name}: unsupported gates {sorted(unsupported)}; only cx/t routed"
        raise ValueError(msg)
    index = {bit: qc.find_bit(bit).index for bit in qc.qubits}
    ops: list[dict] = []
    for inst in qc.data:
        name = inst.operation.name
        qs = [index[q] for q in inst.qubits]
        if name == "cx":
            ops.append(art.logical_cnot(qs[0], qs[1]))
        elif name == "t":
            ops.append(art.logical_t(qs[0]))
        elif name == "tdg":
            ops.append(art.logical_t(qs[0], adjoint=True))
    return qc.num_qubits, ops


# --------------------------------------------------------------------- #
# SCMR layout (ports of compact_layout / square_sparse_layout)          #
# --------------------------------------------------------------------- #

def _perimeter_ring(width: int, height: int) -> list[int]:
    top = list(range(width))
    right = [i * width + width - 1 for i in range(1, height)]
    bottom = [i + width * (height - 1) for i in range(width - 2, -1, -1)]
    left = [i * width for i in range(height - 2, 0, -1)]
    return [*top, *right, *bottom, *left]


def _magic_from_perimeter(width: int, height: int) -> set[int]:
    ring = _perimeter_ring(width, height)
    return {ring[i] for i in range(1, len(ring), 2)}


def scmr_layout(architecture: str, n: int) -> tuple[int, int, set[int]]:
    if architecture == "compact":
        width, height = 2 * math.ceil(n / 2) + 1, 5
    elif architecture == "square_sparse":
        width = height = 2 * math.ceil(math.sqrt(n)) + 3
    else:
        raise ValueError(f"unknown SCMR layout {architecture!r}")
    return width, height, _magic_from_perimeter(width, height)


# --------------------------------------------------------------------- #
# Lift: run-scmr JSON -> rushhour/v2 physical ops                       #
# --------------------------------------------------------------------- #

def _op_kind(gate: dict) -> str:
    op = gate["operation"]
    return op if isinstance(op, str) else next(iter(op))


def _magic_for_path(path_locs: list[int], magic_set: set[int], width: int) -> int:
    end = path_locs[-1]
    for cand in (end - 1, end + 1):
        if cand in magic_set and cand // width == end // width:
            return cand
    for loc in reversed(path_locs):
        for nb in (loc - 1, loc + 1, loc - width, loc + width):
            if nb in magic_set:
                return nb
    raise ValueError(f"no magic cell adjacent to SCMR T path ending at {end}")


def lift(result: dict, width: int, magic_set: set[int]) -> list[dict]:
    """Translate a run-scmr CompilerResult into rushhour/v2 physical ops."""
    steps = result["steps"]

    def cell(loc: int) -> dict:
        return art.patch(loc % width, loc // width)

    qmap = next((s["map"] for s in steps if s.get("map")), {})
    ops: list[dict] = []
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
                # Worst-case-reserved Y-basis correction closing the T teleportation.
                ops.append(art.measure_y(cell(magic)))
            else:
                raise ValueError(f"unexpected SCMR gate kind {kind!r}")
    return ops


# --------------------------------------------------------------------- #
# run-scmr invocation (streaming stdout + graceful-timeout harvest)     #
# --------------------------------------------------------------------- #

def _parse_stdout(text: str) -> dict | None:
    """run-scmr streams newline-delimited JSON of improving solutions
    (`--parallel`) or emits a single object (`--onepass`); take the last valid
    one carrying `steps`."""
    best = None
    for chunk in text.strip().splitlines() or [text.strip()]:
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            import json
            obj = json.loads(chunk)
        except ValueError:
            continue
        if isinstance(obj, dict) and "steps" in obj:
            best = obj  # later solutions supersede earlier ones
    return best


def run_scmr(binary: Path, qasm: Path, architecture: str, mode: str,
             timeout: int, threads: int) -> dict | None:
    """Run run-scmr with a hard wall-clock budget. Returns the routing result, or
    None if it did not finish within `timeout` (killed → the circuit fails)."""
    env = {**os.environ, "RAYON_NUM_THREADS": str(max(1, threads))}
    proc = subprocess.Popen(
        [str(binary), str(qasm), architecture, f"--{mode}"],  # run-scmr wants --parallel/--onepass
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True, env=env,
    )
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)  # exceeded budget → fail
        proc.communicate()
        return None
    return _parse_stdout(out)


# --------------------------------------------------------------------- #
# Per-circuit compile + orchestration                                   #
# --------------------------------------------------------------------- #

def compile_one(spec: dict, circuit_root: Path, out_dir: Path, binary: Path,
                architecture: str, mode: str, timeout: int, threads: int) -> dict:
    name = spec["name"]
    out = out_dir / f"{name}.json"
    num_qubits, circuit_ops = load_circuit(circuit_root / spec["path"])
    width, height, magic_set = scmr_layout(architecture, num_qubits)

    t0 = time.perf_counter()
    result = run_scmr(binary, circuit_root / spec["path"], architecture, mode, timeout, threads)
    wall = time.perf_counter() - t0
    if result is None:
        return {"name": name, "status": "FAIL (timeout)", "wall": wall}

    physical_ops = lift(result, width, magic_set)
    art.write_artifact(
        out, num_qubits=num_qubits, circuit_ops=circuit_ops, physical_ops=physical_ops,
        meta={
            "scmr_architecture": architecture, "scmr_mode": mode,
            "scmr_layout_width": width, "scmr_layout_height": height,
            "scmr_routing_depth": int(result.get("num_steps", len(result["steps"]))),
            "scmr_num_qubits": num_qubits,
        },
    )
    return {"name": name, "status": "ok",
            "depth": int(result.get("num_steps", len(result["steps"]))), "wall": wall}


def main() -> int:
    cores = os.cpu_count() or 8
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("manifest", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--architecture", default="square_sparse", choices=("compact", "square_sparse"))
    p.add_argument("--mode", default="parallel", choices=_VALID_MODES,
                   help="parallel: the paper's SA search (default); onepass: single fast pass")
    p.add_argument("--timeout", type=int, default=3600, help="hard seconds per circuit; else FAIL")
    p.add_argument("--threads", type=int, default=8, help="rayon threads per run-scmr")
    p.add_argument("--jobs", type=int, default=0, help="concurrent circuits (0 = cores/threads)")
    p.add_argument("--bin", type=Path, default=Path(os.environ.get("RUN_SCMR_BIN", _DEFAULT_BIN)))
    p.add_argument("--force", action="store_true", help="recompile even if artifact exists")
    args = p.parse_args()

    if not args.bin.exists():
        print(f"run-scmr not found at {args.bin}; build it in external/qmr-compiler-generator "
              f"(`cargo build --release --bin run-scmr`) or set RUN_SCMR_BIN", file=sys.stderr)
        return 1

    manifest = tomllib.loads(args.manifest.read_text(encoding="utf-8"))
    circuit_root = Path(os.environ.get("CIRCUIT_ROOT", manifest.get("circuit_root", ".")))
    circuits = [c for c in manifest.get("circuit", [])
                if args.force or not (args.out_dir / f"{c['name']}.json").exists()]
    if not circuits:
        print("nothing to do (all artifacts present; use --force to recompile)")
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=True)

    jobs = args.jobs or max(1, cores // max(1, args.threads))
    print(f"scmr: {len(circuits)} circuit(s), mode={args.mode}, jobs={jobs} × {args.threads} threads, "
          f"timeout={args.timeout}s -> {args.out_dir}")

    t0 = time.perf_counter()
    ok = 0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {
            pool.submit(compile_one, spec, circuit_root, args.out_dir, args.bin,
                        args.architecture, args.mode, args.timeout, args.threads): spec["name"]
            for spec in circuits
        }
        for i, fut in enumerate(as_completed(futures), 1):
            name = futures[fut]
            try:
                r = fut.result()
            except Exception as exc:  # noqa: BLE001 — record, don't abort the sweep
                print(f"  [{i}/{len(circuits)}] {name}: error ({exc})")
                continue
            ok += r["status"] == "ok"
            extra = f" depth={r['depth']}" if "depth" in r else ""
            print(f"  [{i}/{len(circuits)}] {name}: {r['status']}{extra} ({r['wall']:.0f}s)")

    print(f"wrote {ok}/{len(circuits)} artifacts to {args.out_dir} in {time.perf_counter()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
