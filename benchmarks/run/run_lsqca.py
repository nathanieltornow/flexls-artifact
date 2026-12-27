"""Sweep the LSQCA load/store baseline over the paper benchmark suite.

For each circuit, evaluate the paper's full point-SAM and line-SAM matrix:
point SAM with one and two banks, line SAM with one, two, and four banks, and
one, two, and four magic-state factories. Factories produce one state every 15
code beats by default. Magic factories are excluded from `space`, matching the
paper's memory-density convention.

One row per circuit, design, bank count, and factory count records LSQCA space,
execution time, spacetime volume, memory density, and magic-state count.

Circuits and their QASM paths are read from a rushhour bench manifest (default
`benchmarks/suite/paper.toml`); `circuit_root` is taken from the manifest and may be
overridden with the CIRCUIT_ROOT environment variable. The vendored lsqca
package under `external/lsqca` is used.

    CIRCUIT_ROOT=/path/to/cliffordt \\
        python benchmarks/run/run_lsqca.py --out benchmarks/data/lsqca.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import tomllib
from pathlib import Path

sys.path.insert(0, str(
    Path(__file__).resolve().parents[2] / "external" / "lsqca" / "src"
))
try:
    from lsqca.compiler.circuit import parse_qasm
    from lsqca.compiler.lower import compile_circuit
    from lsqca.evaluate import evaluate_program, make_floorplan
except ModuleNotFoundError as exc:  # pragma: no cover - environment guard
    sys.exit(f"cannot import lsqca ({exc})")

BANKS = {"point": (1, 2), "line": (1, 2, 4)}
FACTORIES = (1, 2, 4)


def load_manifest(path: Path) -> tuple[Path, list[tuple[str, str]]]:
    with open(path, "rb") as fh:
        man = tomllib.load(fh)
    override = os.environ.get("CIRCUIT_ROOT")
    root = Path(override if override is not None else man["circuit_root"])
    if not root.is_absolute():
        base = Path.cwd() if override is not None else Path(__file__).resolve().parents[2]
        root = (base / root).resolve()
    circuits = [(c["name"], c["path"]) for c in man["circuit"]]
    return root, circuits


def sweep_circuit(name: str, prog, design: str, period: int, writer) -> int:
    """Emit the paper's bank and factory matrix for one circuit and design."""
    rows = 0
    for n_banks in BANKS[design]:
        fp = make_floorplan(design, max(1, prog.n_data_cells), n_banks)
        space = fp.total_cells
        for n_factories in FACTORIES:
            ev = evaluate_program(
                name, prog, design, floorplan=fp, n_factories=n_factories,
                period=period, baseline_makespan=1.0,
            )
            makespan = ev.makespan
            writer.writerow({
                "circuit": name,
                "design": design,
                "n_banks": n_banks,
                "n_factories": n_factories,
                "period": period,
                "n_qubits": ev.n_data_cells,
                "space": space,
                "timesteps": f"{makespan:.0f}",
                "volume": f"{space * makespan:.0f}",
                "memory_density": f"{ev.memory_density:.4f}",
                "n_magic": ev.sim.n_magic,
            })
            rows += 1
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parents[2]
    ap.add_argument("--manifest", type=Path, default=here / "benchmarks" / "suite" / "paper.toml")
    ap.add_argument("--out", type=Path, default=here / "benchmarks" / "data" / "lsqca.csv")
    ap.add_argument("--period", type=int, default=15,
                    help="code beats per distilled magic state per factory")
    ap.add_argument("--circuits", nargs="*", default=None,
                    help="restrict to these circuit names (default: all in manifest)")
    args = ap.parse_args()

    root, circuits = load_manifest(args.manifest)
    if args.circuits:
        keep = set(args.circuits)
        circuits = [(n, p) for n, p in circuits if n in keep]
    print(f"circuit_root={root}  circuits={len(circuits)}  period={args.period}")

    fields = ["circuit", "design", "n_banks", "n_factories", "period", "n_qubits",
              "space", "timesteps", "volume", "memory_density", "n_magic"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for name, rel in circuits:
            path = root / rel
            t0 = time.time()
            try:
                prog = compile_circuit(parse_qasm(path.read_text(encoding="utf-8")))
                n = sum(sweep_circuit(name, prog, d, args.period, writer)
                        for d in BANKS)
                fh.flush()
                print(f"  {name:24} {n:2d} rows  {time.time() - t0:6.1f}s")
            except Exception as exc:  # noqa: BLE001 - report and continue
                print(f"  {name:24} SKIP: {type(exc).__name__}: {exc}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
