"""Generate rushhour/v2 SCMR artifacts for every circuit in a bench suite.

SCMR's layout depends only on (num_qubits, architecture), so one artifact per
circuit covers every (chip, d) combination — `rushhour score` scores it under each
chip's noise model in turn.

Circuits compile in parallel (`--jobs`), each in its own process with a hard
wall-clock timeout and a memory cap (see `benchmarks._parallel`) so heavy circuits
can't hang or OOM the host. SCMR is deterministic, so there is no seed sweep.

    CIRCUIT_ROOT=benchmarks/suite/circuits_cxt python -m benchmarks.run.run_scmr \\
        --suite benchmarks/suite/paper.toml --out artifacts/scmr/ --jobs 32
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tomllib
from pathlib import Path

from benchmarks._parallel import run_pool


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", type=Path, required=True, help="bench TOML manifest")
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument("--architecture", default="square_sparse", choices=("compact", "square_sparse"))
    p.add_argument("--mode", default="--parallel", choices=("--parallel", "--onepass"))
    p.add_argument("--timeout", type=int, default=3600, help="seconds per circuit (1 hr, matching DASCOT's setup)")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--mem-gb", type=float, default=8.0, help="address-space cap per circuit")
    p.add_argument("--force", action="store_true", help="recompile even if artifact exists")
    args = p.parse_args()

    manifest = tomllib.loads(args.suite.read_text(encoding="utf-8"))
    circuit_root = Path(os.environ.get("CIRCUIT_ROOT", manifest.get("circuit_root", ".")))
    circuits = manifest.get("circuit", [])
    if not circuits:
        print("no circuits in manifest", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, list[str]]] = []
    for spec in circuits:
        name = spec["name"]
        out = args.out / f"{name}.json"
        if out.exists() and not args.force:
            continue
        tasks.append((
            name,
            [sys.executable, "-m", "benchmarks._compile_one",
             "--compiler", "scmr",
             "--qasm", str(circuit_root / spec["path"]),
             "--out", str(out),
             "--architecture", args.architecture,
             # `=` form: the SCMR mode values start with `-` (`--parallel`),
             # which argparse won't accept as a separate `--mode <val>` token.
             f"--mode={args.mode}",
             "--timeout", str(args.timeout)],
        ))

    print(f"scmr: {len(tasks)} circuit(s), jobs={args.jobs}, "
          f"timeout={args.timeout}s, mem={args.mem_gb}GB -> {args.out}")

    def report(i, n, name, res):
        tag = "ok" if res["rc"] == 0 else ("TIMEOUT" if res["timed_out"] else "FAIL")
        line = next((l for l in reversed(res["out"].splitlines()) if l.strip().startswith("{")), "")
        extra = ""
        if line:
            try:
                d = json.loads(line)
                extra = f" q={d.get('num_qubits')} depth={d.get('scmr_routing_depth')}"
            except json.JSONDecodeError:
                pass
        print(f"  [{i}/{n}] {name}: {tag}{extra} ({res['secs']:.0f}s)")

    t0 = time.perf_counter()
    results = run_pool(tasks, jobs=args.jobs, timeout=args.timeout + 30, mem_gb=args.mem_gb, on_done=report)

    ok = sum(1 for r in results.values() if r["rc"] == 0)
    print(f"wrote {ok}/{len(tasks)} artifacts to {args.out} in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
