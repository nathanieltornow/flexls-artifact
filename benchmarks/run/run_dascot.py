"""Generate rushhour/v2 DASCOT artifacts for every circuit in a bench suite.

DASCOT's layout depends only on (num_qubits, architecture), so one artifact per
circuit covers every (chip, d) combination — `rushhour score` scores it under each
chip's noise model in turn.

Circuits compile in parallel (`--jobs`), each in its own process with a hard
wall-clock timeout and a memory cap (see `benchmarks._parallel`) so heavy circuits
can't hang or OOM the host.

DASCOT is a randomized solver. The paper (arXiv:2311.18042, §6) allots a **1 hr
timeout per run on one core** and reports the **mean of 20 trials** with a 95% CI —
hence the defaults `--timeout 3600 --seeds 20`. We keep every trial artifact
(`<name>.s<seed>.json`) so the comparison can take that mean (`--reduce keep`,
default); `--reduce best` additionally emits `<name>.json` = the lowest-volume
trial, for a best-of-N protocol instead.

    CIRCUIT_ROOT=benchmarks/suite/circuits_cxt python -m benchmarks.run.run_dascot \\
        --suite benchmarks/suite/paper.toml --out artifacts/dascot/ --jobs 64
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


def _volume(artifact: Path) -> float | None:
    """Space-time volume (layout area × routing steps) from artifact meta."""
    try:
        meta = json.loads(artifact.read_text(encoding="utf-8")).get("meta", {})
        return meta["dascot_layout_width"] * meta["dascot_layout_height"] * meta["dascot_num_steps"]
    except (OSError, KeyError, json.JSONDecodeError):
        return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", type=Path, required=True, help="bench TOML manifest")
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument(
        "--architecture", default="square_sparse_layout",
        choices=("square_sparse_layout", "compact_layout"),
    )
    p.add_argument("--timeout", type=int, default=3600, help="seconds per run (paper: 3600)")
    p.add_argument("--mode", choices=("full", "limited", "randroute"), default="full",
                   help="routing effort: full DASCOT, half-iteration limited, or zero-search randroute")
    p.add_argument("--seeds", type=int, default=20, help="trials per circuit (paper: 20)")
    p.add_argument("--reduce", choices=("keep", "best"), default="keep",
                   help="keep: all trials for the mean (paper); best: also emit lowest-volume <name>.json")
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

    # One task per (circuit, seed) trial, cached per trial artifact.
    tasks: list[tuple[tuple[str, int], list[str]]] = []
    for spec in circuits:
        name = spec["name"]
        for seed in range(args.seeds):
            trial = args.out / f"{name}.s{seed}.json"
            if trial.exists() and not args.force:
                continue
            tasks.append((
                (name, seed),
                [sys.executable, "-m", "benchmarks._compile_one",
                 "--compiler", "dascot",
                 "--qasm", str(circuit_root / spec["path"]),
                 "--out", str(trial),
                 "--architecture", args.architecture,
                 "--timeout", str(args.timeout),
                 "--seed", str(seed),
                 "--dascot-mode", args.mode],
            ))

    print(f"dascot: {len(tasks)} trial(s) "
          f"({len(circuits)} circuits × {args.seeds} seed(s)), jobs={args.jobs}, "
          f"timeout={args.timeout}s, mem={args.mem_gb}GB, reduce={args.reduce} -> {args.out}")

    def report(i, n, key, res):
        name, seed = key
        tag = "ok" if res["rc"] == 0 else ("TIMEOUT" if res["timed_out"] else "FAIL")
        detail = f" — {res['err'].splitlines()[-1]}" if res["rc"] != 0 and res["err"] else ""
        print(f"  [{i}/{n}] {name} s{seed}: {tag} ({res['secs']:.0f}s){detail}")

    t0 = time.perf_counter()
    run_pool(tasks, jobs=args.jobs, timeout=args.timeout + 30, mem_gb=args.mem_gb, on_done=report)

    # Per circuit, how many trials landed (whether from this run or cached).
    trials = {spec["name"]: [s for s in range(args.seeds)
                             if (args.out / f"{spec['name']}.s{s}.json").exists()]
              for spec in circuits}
    if args.reduce == "best":
        for name, seeds in trials.items():
            scored = [(_volume(args.out / f"{name}.s{s}.json"), s) for s in seeds]
            scored = [(v, s) for v, s in scored if v is not None]
            if scored:
                _, best = min(scored)
                (args.out / f"{name}.json").write_bytes((args.out / f"{name}.s{best}.json").read_bytes())

    done = sum(1 for s in trials.values() if s)
    print(f"{sum(len(s) for s in trials.values())} trials across {done}/{len(circuits)} circuits "
          f"in {args.out} ({time.perf_counter() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
