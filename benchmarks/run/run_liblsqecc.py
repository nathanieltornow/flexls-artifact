"""Compile a bench suite with liblsqecc (LSC) and record routing volume vs size.

liblsqecc (Watkins, Tan et al., Quantum 2024, arXiv:2302.02459) streams a
Clifford+T circuit through a static lattice-surgery layout (Litinski "compact",
1.5n+3 tiles) and reports the realized spacetime volume. Its layout depends only
on the circuit, so — like SCMR — one run per circuit covers every (chip, d): the
volume is logical and distance-independent.

This runner is the liblsqecc analogue of ``run_topols``: it sweeps a suite, gives
each circuit a hard wall-clock budget, and writes one CSV row per circuit with the
grid footprint, slice count (depth), and a volume breakdown.

For a Clifford-only ablation the comparison axis is the
**routing + data** volume. The "compact" layout statically reserves distillation
tiles even when the circuit has no T gates, so the raw ``volume`` over-counts a
factory that never fires; ``volume_excl_magic`` (= ``alg_volume + routing_volume``)
strips that reservation for an apples-to-apples comparison against rushhour's
``active_volume`` / ``bbox_volume`` (rushhour reserves no cultivation row when
``n_t == 0``).

    CIRCUIT_ROOT=benchmarks/suite/circuits python -m benchmarks.run.run_liblsqecc \\
        --suite benchmarks/suite/paper.toml --out results/clifford/ --jobs 16
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from benchmarks.baselines import liblsqecc

FIELDS = [
    "name", "family", "num_qubits", "t_count", "status", "wall_s",
    "architecture", "materialized", "grid_height", "grid_width", "num_steps",
    "reported_slices", "volume", "alg_volume", "magic_volume", "routing_volume",
    "volume_excl_magic", "ls_instructions",
]

_NAME_RE = re.compile(r"^(.*)_n\d+$")


def _family(name: str) -> str:
    m = _NAME_RE.match(name)
    return m.group(1) if m else name


def _t_count(circuit: object) -> int:
    ops = circuit.count_ops()
    return int(ops.get("t", 0) + ops.get("tdg", 0))


def _metrics_to_row(name: str, num_qubits: int, t_count: int, m: dict) -> dict:
    """Map the adapter's Σ-volume dict onto a CSV row."""
    return {
        "name": name,
        "family": _family(name),
        "num_qubits": num_qubits,
        "t_count": t_count,
        "status": "ok",
        "architecture": m["architecture"],
        "materialized": m["materialized"],
        "grid_height": m.get("grid_height", ""),
        "grid_width": m.get("grid_width", ""),
        "num_steps": m.get("num_steps", ""),
        "reported_slices": m["reported_slices"],
        "volume": round(m["total_volume"], 2),
        "alg_volume": round(m["other_active_volume"], 2),
        "magic_volume": round(m["distillation_volume"], 2),
        "routing_volume": round(m["unused_routing_volume"] + m["dead_volume"], 2),
        "volume_excl_magic": round(m["volume_excl_magic"], 2),
        "ls_instructions": m["ls_instructions"],
    }


def _compile_one(spec: dict, circuit_root: Path, out_dir: Path, architecture: str,
                 timeout: int, materialize: bool, extra_args: tuple, force: bool) -> dict:
    from qiskit import qasm2

    name = spec["name"]
    artifact = out_dir / f"{name}{liblsqecc.ARTIFACT_SUFFIX}"
    row = {k: "" for k in FIELDS}
    row["name"] = name
    row["family"] = _family(name)
    row["architecture"] = architecture

    circuit = qasm2.load(str(circuit_root / spec["path"]),
                         custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    row["num_qubits"] = int(circuit.num_qubits)
    row["t_count"] = _t_count(circuit)

    if artifact.exists() and not force:
        return _metrics_to_row(name, row["num_qubits"], row["t_count"],
                               liblsqecc.extract(artifact))

    t0 = time.perf_counter()
    try:
        m = liblsqecc.measure(circuit, artifact_path=artifact,
                              architecture=architecture, timeout=timeout,
                              materialize_slices=materialize, extra_args=extra_args)
        row = _metrics_to_row(name, row["num_qubits"], row["t_count"], m)
    except (RuntimeError, ValueError) as exc:
        row["status"] = "timeout" if "timed out" in str(exc) else "error"
    row["wall_s"] = round(time.perf_counter() - t0, 1)
    return row


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", type=Path, required=True, help="bench TOML manifest")
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument("--architecture", default="compact",
                   choices=("compact", "compact_no_clogging", "edpc"),
                   help="liblsqecc layout passed as -L (default: compact / Litinski)")
    p.add_argument("--timeout", type=int, default=3600,
                   help="wall-clock budget per circuit (seconds)")
    p.add_argument("--disttime", type=int, default=None,
                   help="magic-state distillation time, slicer -L --disttime (default 10); "
                        "only affects Clifford+T circuits. Tags the output as <arch>_dt<N>.")
    p.add_argument("--materialize", action="store_true",
                   help="also dump+parse the slice JSON for exact grid/depth "
                        "(O(volume) memory — only for small circuits)")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--force", action="store_true", help="recompile even if artifact exists")
    args = p.parse_args()

    manifest = tomllib.loads(args.suite.read_text(encoding="utf-8"))
    circuit_root = Path(os.environ.get("CIRCUIT_ROOT", manifest.get("circuit_root", ".")))
    circuits = manifest.get("circuit", [])
    if not circuits:
        print("no circuits in manifest", file=sys.stderr)
        return 1
    # A run is identified by (layout, disttime); the tag keys both the per-run
    # artifact subdir and the CSV so layouts / disttimes don't clobber each other.
    extra_args = ("--disttime", str(args.disttime)) if args.disttime is not None else ()
    tag = args.architecture + (f"_dt{args.disttime}" if args.disttime is not None else "")
    art_dir = args.out / tag
    art_dir.mkdir(parents=True, exist_ok=True)

    mode = "materialize" if args.materialize else "stats-only (--noslices)"
    print(f"liblsqecc: {len(circuits)} circuit(s), tag={tag}, mode={mode}, "
          f"jobs={args.jobs}, timeout={args.timeout}s -> {args.out}")

    rows: list[dict] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(_compile_one, spec, circuit_root, art_dir, args.architecture,
                        args.timeout, args.materialize, extra_args, args.force): spec["name"]
            for spec in circuits
        }
        for i, fut in enumerate(as_completed(futures), 1):
            name = futures[fut]
            try:
                row = fut.result()
            except Exception as exc:  # noqa: BLE001 - record, don't abort the sweep
                row = {k: "" for k in FIELDS}
                row.update(name=name, family=_family(name), status="error")
                print(f"  [{i}/{len(circuits)}] {name}: error ({exc})")
            else:
                depth = row["num_steps"] or f"~{row['reported_slices']}"
                print(f"  [{i}/{len(circuits)}] {name}: {row['status']} "
                      f"q={row['num_qubits']} depth={depth} vol={row['volume']} "
                      f"vol_excl_magic={row['volume_excl_magic']} ({row['wall_s']}s)")
            rows.append(row)

    rows.sort(key=lambda r: (r.get("family") or "", r.get("num_qubits") or 0))
    csv_path = args.out / f"liblsqecc_{tag}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    ok = sum(1 for r in rows if r["status"] == "ok")
    print(f"wrote {ok}/{len(rows)} compiled, {csv_path} in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
