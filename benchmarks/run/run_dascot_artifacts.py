#!/usr/bin/env python3
"""Standalone DASCOT baseline: compile a manifest's circuits and write artifacts.

Self-contained — depends only on ``_rushhour_artifact`` (the artifact writer) and
the vendored ``dascot`` solver. DASCOT has no
binary/CLI (it is an in-process Python simulated-annealing mapper+router), so
unlike SCMR there is nothing to shell out to; we import it and lift its result.

    python benchmarks/run/run_dascot_artifacts.py <manifest.toml> <out_dir>

DASCOT's router is randomized (un-seeded ``random``/``numpy.random``), so — per the
paper — we seed each run and sweep ``--seeds`` trials, writing one artifact per
trial ``<out_dir>/<name>.s<seed>.json`` (the scorer aggregates seeds).

Parallelism: the solver is single-threaded CPU-bound Python, so we run trials in
parallel processes (``--jobs``), one ``(circuit, seed)`` per process — sidestepping
the GIL. Each trial gets a hard wall-clock budget (``--timeout``, default 1 h):
DASCOT raises if it hits the budget mid-route, and a trial still alive past it is
SIGKILLed; either way that trial **fails** (no artifact) — no retry, no partial.

Inputs: the manifest's ``circuit_root`` (or ``$CIRCUIT_ROOT``) and ``[[circuit]]``
list. DASCOT routes only CX and T; the input circuit is asserted to contain
nothing else.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import queue as _queue
import sys
import time
import tomllib
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "baselines"))  # for _rushhour_artifact
from external import dascot as _dascot  # noqa: E402
import _rushhour_artifact as art  # noqa: E402

_VALID_LAYOUTS = ("square_sparse_layout", "compact_layout")
_VALID_MODES = ("full", "limited", "randroute")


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
# Lift: DASCOT result -> rushhour/v2 physical ops                       #
# --------------------------------------------------------------------- #

def _magic_for_path(path_locs: list[int], magic_set: set[int], width: int) -> int:
    end = path_locs[-1]
    for cand in (end - 1, end + 1):
        if cand in magic_set and cand // width == end // width:
            return cand
    for loc in reversed(path_locs):
        for nb in (loc - 1, loc + 1, loc - width, loc + width):
            if nb in magic_set:
                return nb
    raise ValueError(f"no magic cell adjacent to DASCOT T path ending at {end}")


def lift(result: dict) -> list[dict]:
    """Translate a DASCOT result into rushhour/v2 physical ops."""
    arch = result["arch"]
    width = int(arch["width"])
    magic_set = {int(c) for c in arch.get("magic_states") or []}
    qmap = {int(k): int(v) for k, v in result["map"].items()}

    def cell(loc: int) -> dict:
        return art.patch(loc % width, loc // width)

    ops: list[dict] = []
    for q in sorted(qmap):
        ops.append(art.alloc(q, cell(qmap[q]), rotation="XZ"))

    for step in result["steps"]:
        for gate in step:
            op = gate["op"]
            qubits = gate["qubits"]
            path_locs = list(gate.get("path") or [])
            if op == "cx":
                control, target = qmap[int(qubits[0])], qmap[int(qubits[1])]
                path = [cell(loc) for loc in path_locs if loc not in {control, target}]
                ops.append(art.cnot(cell(control), cell(target), path))
            elif op in ("t", "tdg"):
                target = qmap[int(qubits[0])]
                magic = _magic_for_path(path_locs, magic_set, width)
                path = [cell(loc) for loc in path_locs if loc not in {target, magic}]
                ops.append(art.cultivate_magic(cell(magic)))
                ops.append(art.t_gate(cell(target), cell(magic), path, adjoint=(op == "tdg")))
                # Worst-case-reserved Y-basis correction closing the T teleportation.
                ops.append(art.measure_y(cell(magic)))
            else:
                raise ValueError(f"unexpected DASCOT gate op {op!r} (only cx/t/tdg routed)")
    return ops


# --------------------------------------------------------------------- #
# Per-trial worker (runs in a pool process)                             #
# --------------------------------------------------------------------- #

def compile_trial(task: tuple, q) -> None:
    """One (circuit, seed) trial in a child process: route, lift, write
    `<name>.s<seed>.json`, and report status on `q`. `_dascot.route` raises if it
    hits its in-process `timeout` (partial routing) → recorded as a failure."""
    name, qasm, out, architecture, timeout, seed, mode = task
    try:
        num_qubits, circuit_ops = load_circuit(Path(qasm))
        result = _dascot.route(Path(qasm), architecture, timeout, seed=seed, mode=mode)
        physical_ops = lift(result)
        arch = result["arch"]
        art.write_artifact(
            Path(out), num_qubits=num_qubits, circuit_ops=circuit_ops, physical_ops=physical_ops,
            meta={
                "dascot_architecture": architecture, "dascot_mode": mode, "dascot_seed": seed,
                "dascot_layout_width": int(arch["width"]), "dascot_layout_height": int(arch["height"]),
                "dascot_num_steps": len(result["steps"]), "dascot_num_qubits": num_qubits,
            },
        )
        q.put((name, seed, "ok"))
    except Exception as exc:  # noqa: BLE001 — record, don't abort the sweep
        q.put((name, seed, f"FAIL — {exc}"))


def run_bounded(tasks: list[tuple], jobs: int, timeout: int) -> dict[tuple, str]:
    """Run each trial in its own process, at most `jobs` at a time. A trial still
    alive `timeout` (+grace) after it started is SIGKILLed and recorded as a hard
    timeout. Returns {(name, seed): status}."""
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    grace = 120  # let route() raise its own timeout cleanly before we hard-kill
    status: dict[tuple, str] = {}
    running: dict = {}  # proc -> (key, deadline)
    pending = list(tasks)
    total = len(tasks)

    def drain() -> None:
        while True:
            try:
                name, seed, st = q.get_nowait()
            except _queue.Empty:
                return
            status[(name, seed)] = st
            print(f"  [{len(status)}/{total}] {name} s{seed}: {st}")

    while pending or running:
        while pending and len(running) < jobs:
            task = pending.pop()
            key = (task[0], task[5])  # (name, seed)
            p = ctx.Process(target=compile_trial, args=(task, q))
            p.start()
            running[p] = (key, time.monotonic() + timeout + grace)
        drain()
        for p in list(running):
            key, deadline = running[p]
            if not p.is_alive():
                p.join()
                del running[p]
            elif time.monotonic() > deadline:
                p.kill()  # SIGKILL — route ignored its own budget
                p.join()
                del running[p]
                if key not in status:
                    status[key] = "FAIL — hard timeout"
                    print(f"  [{len(status)}/{total}] {key[0]} s{key[1]}: {status[key]}")
        time.sleep(0.2)
    drain()
    return status


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("manifest", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--architecture", default="square_sparse_layout", choices=_VALID_LAYOUTS)
    p.add_argument("--mode", default="full", choices=_VALID_MODES,
                   help="routing effort: full DASCOT, limited (~half search), or randroute (no SA)")
    p.add_argument("--seeds", type=int, default=20, help="trials per circuit (paper: 20)")
    p.add_argument("--timeout", type=int, default=3600, help="in-process seconds per trial (paper: 3600)")
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 8, help="concurrent trials")
    p.add_argument("--force", action="store_true", help="recompile even if artifact exists")
    args = p.parse_args()

    manifest = tomllib.loads(args.manifest.read_text(encoding="utf-8"))
    circuit_root = Path(os.environ.get("CIRCUIT_ROOT", manifest.get("circuit_root", ".")))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for spec in manifest.get("circuit", []):
        for seed in range(args.seeds):
            out = args.out_dir / f"{spec['name']}.s{seed}.json"
            if out.exists() and not args.force:
                continue
            tasks.append((spec["name"], str(circuit_root / spec["path"]), str(out),
                          args.architecture, args.timeout, seed, args.mode))
    if not tasks:
        print("nothing to do (all trials present; use --force to recompile)")
        return 0

    n_circ = len({t[0] for t in tasks})
    print(f"dascot: {len(tasks)} trial(s) ({n_circ} circuits × {args.seeds} seeds), "
          f"mode={args.mode}, jobs={args.jobs}, timeout={args.timeout}s -> {args.out_dir}")

    t0 = time.perf_counter()
    status = run_bounded(tasks, args.jobs, args.timeout)
    ok = sum(1 for st in status.values() if st == "ok")
    print(f"wrote {ok}/{len(tasks)} artifacts to {args.out_dir} in {time.perf_counter()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
