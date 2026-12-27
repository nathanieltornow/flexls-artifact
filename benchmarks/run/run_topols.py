"""Compile a bench suite with TopoLS and record compile time vs circuit size.

TopoLS (arXiv:2601.23109) maps a circuit to a 3D ZX block diagram via a
per-layer Monte-Carlo tree search. Its search is anytime: each sliced layer is
given a fixed MCTS budget (``--time-bound`` seconds, ``--iter-num`` iterations),
so total compile time grows with the number of sliced layers, i.e. with circuit
depth and non-Clifford count. This runner sweeps a suite, gives each circuit a
hard wall-clock budget (``--timeout``), and writes one row per circuit with the
measured compile time, output volume, and z-makespan. Circuits that exceed the
budget are recorded as ``timeout`` (right-censored compile time), not dropped.

Magic-state distillation/factory cost is outside TopoLS's volume (it treats T
nodes as consumed at the layout boundary), so the volume here is a Clifford
routing volume; compare it through a paradigm-neutral floor, not directly.

    CIRCUIT_ROOT=benchmarks/suite/circuits python -m benchmarks.run.run_topols \\
        --suite benchmarks/suite/paper.toml --out results/topols/ --jobs 38
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from benchmarks.baselines import topols

FIELDS = [
    "name", "num_qubits", "t_count", "status",
    "wall_s", "mcts_s", "num_steps", "volume", "active_volume",
    "grid_height", "grid_width",
]


def _t_count(circuit: object) -> int:
    ops = circuit.count_ops()
    return int(ops.get("t", 0) + ops.get("tdg", 0))


def _compile_one(spec: dict, circuit_root: Path, out_dir: Path,
                 timeout: int, time_bound: int, iter_num: int, force: bool) -> dict:
    from qiskit import qasm2

    name = spec["name"]
    artifact = out_dir / f"{name}{topols.ARTIFACT_SUFFIX}"
    row = {k: "" for k in FIELDS}
    row["name"] = name

    circuit = qasm2.load(str(circuit_root / spec["path"]),
                         custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    row["num_qubits"] = int(circuit.num_qubits)
    row["t_count"] = _t_count(circuit)

    if artifact.exists() and not force:
        m = topols.extract(artifact)
        row.update(status="ok", num_steps=m["num_steps"], volume=m["volume"],
                   active_volume=m["active_volume"],
                   grid_height=m["grid_height"], grid_width=m["grid_width"])
        return row

    t0 = time.perf_counter()
    try:
        m = topols.measure(circuit, artifact_path=artifact, timeout=timeout,
                           time_bound=time_bound, iter_num=iter_num)
        row.update(status="ok", num_steps=m["num_steps"], volume=m["volume"],
                   active_volume=m["active_volume"],
                   grid_height=m["grid_height"], grid_width=m["grid_width"])
    except RuntimeError as exc:
        row["status"] = "timeout" if "timed out" in str(exc) else "error"
    row["wall_s"] = round(time.perf_counter() - t0, 1)
    if artifact.exists():
        try:
            row["mcts_s"] = round(float(topols.load_topols_result(artifact)["compilation_time"]), 1)
        except (KeyError, OSError):
            pass
    return row


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", type=Path, required=True, help="bench TOML manifest")
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument("--timeout", type=int, default=3600, help="wall-clock budget per circuit (seconds)")
    p.add_argument("--time-bound", type=int, default=2, help="MCTS budget per sliced layer (seconds)")
    p.add_argument("--iter-num", type=int, default=1000, help="MCTS iterations per sliced layer")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--force", action="store_true", help="recompile even if artifact exists")
    args = p.parse_args()

    manifest = tomllib.loads(args.suite.read_text(encoding="utf-8"))
    circuit_root = Path(os.environ.get("CIRCUIT_ROOT", manifest.get("circuit_root", ".")))
    circuits = manifest.get("circuit", [])
    if not circuits:
        print("no circuits in manifest", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"topols: {len(circuits)} circuit(s), jobs={args.jobs}, timeout={args.timeout}s, "
          f"time_bound={args.time_bound}s iter_num={args.iter_num} -> {args.out}")

    rows: list[dict] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(_compile_one, spec, circuit_root, args.out,
                        args.timeout, args.time_bound, args.iter_num, args.force): spec["name"]
            for spec in circuits
        }
        for i, fut in enumerate(as_completed(futures), 1):
            name = futures[fut]
            try:
                row = fut.result()
            except Exception as exc:  # noqa: BLE001 - record, don't abort the sweep
                row = {k: "" for k in FIELDS}
                row.update(name=name, status="error")
                print(f"  [{i}/{len(circuits)}] {name}: error ({exc})")
            else:
                print(f"  [{i}/{len(circuits)}] {name}: {row['status']} "
                      f"q={row['num_qubits']} t={row['t_count']} "
                      f"wall={row['wall_s']}s steps={row['num_steps']} vol={row['volume']}")
            rows.append(row)

    rows.sort(key=lambda r: (r.get("t_count") or 0, r.get("num_qubits") or 0))
    csv_path = args.out / "topols_scaling.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    ok = sum(1 for r in rows if r["status"] == "ok")
    print(f"wrote {ok}/{len(rows)} compiled, {csv_path} in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
