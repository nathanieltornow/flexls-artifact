"""Export a suite's circuits through the TACO Clifford reduction to QASM on disk.

Loads each circuit named in a suite manifest, applies ``nwqec``'s FTQC-aware
Clifford reduction, and writes the reduced QASM under ``--out-dir`` at the same
relative path the manifest gives it. The reduced set is then usable in place of
the original by pointing the manifest's circuit root at the output directory:

    CIRCUIT_ROOT=benchmarks/suite/circuits_taco_reduced ...

Usage:

    uv run --group bench python -m benchmarks.run.export_taco_reduced \
        --suite benchmarks/suite/paper.toml
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tomllib
from pathlib import Path

import nwqec

# Gates the reduction emits, tagged magic (state injections that consume a
# distilled resource). Matches the histogram bucketing in run_taco.py.
MAGIC = {"t", "tdg", "rx"}

GATE_RE = re.compile(r"^\s*(\w+)(?:\([^)]*\))?\s")
SKIP = {"OPENQASM", "include", "qreg", "creg", "gate"}


def magic_count(qasm: str) -> int:
    """T + Tdg + Rx(±pi/4) gates in a reduced-circuit QASM."""
    n = 0
    for line in qasm.splitlines():
        m = GATE_RE.match(line)
        if m and m.group(1) not in SKIP and m.group(1) in MAGIC:
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", required=True)
    ap.add_argument(
        "--out-dir", default="benchmarks/suite/circuits_taco_reduced"
    )
    args = ap.parse_args()

    manifest = tomllib.loads(Path(args.suite).read_text())
    root = Path(os.environ.get("CIRCUIT_ROOT", manifest["circuit_root"]))
    out_dir = Path(args.out_dir)
    specs = manifest["circuit"]
    print(f"export: {len(specs)} circuits -> {out_dir}", file=sys.stderr)

    for s in specs:
        circ = nwqec.load_qasm(str(root / s["path"]))
        qasm = nwqec.to_clifford_reduction(circ).to_qasm_str()
        dest = out_dir / s["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(qasm)
        print(f"  {s['name']}: magic={magic_count(qasm)} -> {dest}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
