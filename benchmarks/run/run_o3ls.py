"""Compile a bench suite with the O3LS baseline and record its logical geometry.

O3LS (Zhu et al., arXiv:2604.15099) is an optimizing lattice-surgery compiler:
it searches a squeezed data layout, cancels Pauli-Y rotations, schedules loosely,
and maps rotation-heavy qubits to boundary-exposing patches. For each circuit it
produces a single logical design -- a patch count and a time-step makespan -- that
this runner records so the design can be priced on the same footing as the other
frontiers. Boards are emitted as a ladder from the minimal feasible side upward
(one row per size), so the comparison prices every size and keeps the
Pareto-optimal ones — superseding a single error-rate-chosen board.

The vendored copy under ``external/o3ls`` is used by default; ``O3LS_ROOT``
overrides it. Circuits are the manifest's Clifford+T set (``CIRCUIT_ROOT``
overrides the manifest ``circuit_root``). Only the geometry is recorded here -- the
logical patch count, the makespan, and the magic (pi/8) count -- not O3LS's own
logical-error estimate, so the design can be repriced through whatever cost model
the comparison uses.

    O3LS_ROOT=../o3ls CIRCUIT_ROOT=../ftbench-ct/cliffordt \\
        python -m benchmarks.run.run_o3ls \\
            --suite benchmarks/suite/paper.toml \\
            --out benchmarks/data/o3ls.csv --jobs 8
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

FIELDS = ["circuit", "n", "n_t", "tiles", "time_steps", "occupied_blocks",
          "rotation_time_fraction", "wall_s"]


def _import_o3ls():
    root = os.environ.get(
        "O3LS_ROOT",
        str(Path(__file__).resolve().parents[2] / "external" / "o3ls"),
    )
    sys.path.insert(0, str(Path(root).expanduser().resolve()))
    try:
        import o3ls  # noqa: F401
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "cannot import o3ls; set O3LS_ROOT to its checkout"
        ) from exc


def _compile_one(name: str, path: str, distance: int, alpha_e: float,
                 n_boards: int) -> list[dict]:
    _import_o3ls()
    from o3ls import parse_qasm
    from o3ls.compiler import compile_circuit
    from o3ls.layout_search import feasible_boards
    from o3ls.pauli import PI_8
    from o3ls.pbc import to_pbc

    src = Path(path).read_text()
    circuit = parse_qasm(src, name=name)
    n_t = sum(1 for r in to_pbc(circuit) if r.angle == PI_8)
    rows = []
    for board in feasible_boards(circuit.n, alpha_e, n_boards=n_boards):
        t0 = time.time()
        res = compile_circuit(circuit, layout=board, y_cancel=True, loose=True,
                              edge_map=True, alpha_e=alpha_e, d=distance,
                              compiler_name="O3LS")
        rows.append({
            "circuit": name,
            "n": circuit.n,
            "n_t": n_t,
            "tiles": res.board_tiles,
            "time_steps": res.time_steps,
            "occupied_blocks": res.occupied_blocks,
            "rotation_time_fraction": res.rotation_time_fraction,
            "wall_s": round(time.time() - t0, 3),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", required=True, help="manifest TOML with [[circuit]] entries")
    ap.add_argument("--out", required=True, help="output CSV path")
    ap.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    ap.add_argument("--distance", type=int, default=9,
                    help="code distance the layout search targets (pricing is done later)")
    ap.add_argument("--alpha-e", type=float, default=0.2, help="layout density factor")
    ap.add_argument("--boards", type=int, default=5,
                    help="board sizes per circuit, from the minimal feasible side upward")
    ap.add_argument("--only", nargs="*", default=None,
                    help="restrict to these circuit names")
    args = ap.parse_args()

    manifest = tomllib.loads(Path(args.suite).read_text())
    root = Path(os.environ.get("CIRCUIT_ROOT", manifest["circuit_root"]))
    specs = manifest["circuit"]
    if args.only:
        wanted = set(args.only)
        specs = [s for s in specs if s["name"] in wanted]

    jobs = [(s["name"], str(root / s["path"])) for s in specs]
    print(f"o3ls sweep: {len(jobs)} circuits | layout targets d={args.distance}", file=sys.stderr)

    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(_compile_one, name, path, args.distance, args.alpha_e,
                        args.boards): name
            for name, path in jobs
        }
        for fut in as_completed(futures):
            name = futures[fut]
            try:
                circ_rows = fut.result()
            except Exception as exc:  # noqa: BLE001 -- one bad circuit shouldn't sink the sweep
                print(f"  {name}: FAILED ({exc})", file=sys.stderr)
                continue
            rows.extend(circ_rows)
            pts = " ".join(f"{r['tiles']}t/{r['time_steps']}s" for r in circ_rows)
            print(f"  {name}: {pts}", file=sys.stderr)

    rows.sort(key=lambda r: (r["circuit"], r["tiles"]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)", file=sys.stderr)


if __name__ == "__main__":
    main()
