"""Compile ONE circuit with one baseline, in a fresh process.

Invoked as a subprocess by the parallel runners (`run_dascot` / `run_scmr`) so each
circuit gets a hard wall-clock timeout, a memory cap, and a clean address space.
Writes a rushhour/v2 artifact and prints a one-line JSON of stats (including
`volume`, used to pick the best seed of a randomized compiler).

    python -m benchmarks._compile_one --compiler dascot --qasm a.qasm --out a.json \\
        --architecture square_sparse_layout --timeout 300 --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compiler", choices=("dascot", "scmr"), required=True)
    ap.add_argument("--qasm", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--architecture", required=True)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="--parallel", help="SCMR routing mode")
    ap.add_argument("--dascot-mode", default="full", help="DASCOT routing effort (full/limited/randroute)")
    args = ap.parse_args(argv)

    if args.compiler == "dascot":
        from benchmarks.baselines.wisq_dascot import compile_dascot

        stats = compile_dascot(
            args.qasm, args.out, architecture=args.architecture,
            timeout=args.timeout, seed=args.seed, mode=args.dascot_mode,
        )
        w, h = stats["dascot_layout"]
        volume = w * h * stats["dascot_num_steps"]
    else:
        from benchmarks.baselines.amaro_scmr import compile_scmr

        stats = compile_scmr(
            args.qasm, args.out, architecture=args.architecture, mode=args.mode, timeout=args.timeout
        )
        w, h = stats["scmr_layout"]
        volume = w * h * stats["scmr_routing_depth"]

    flat = {k: v for k, v in stats.items() if isinstance(v, (int, float, str))}
    print(json.dumps({"volume": volume, **flat}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
