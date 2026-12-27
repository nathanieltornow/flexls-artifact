"""Run the O3LS-vs-baseline comparison on the real QASMBench/MQT benchmarks.

Each (benchmark, compiler) pair is an independent task, dispatched across all
available cores.  Circuits are loaded from QASMBench and lowered to Clifford+T
with GridSynth (cached on disk + per-worker).  Results are written to a JSON
file and a summary table of average reductions is printed.

Usage:
    python evaluation/run_real.py [--suite small|full] [--procs N] [--out results.json]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import time
from multiprocessing import Pool

from o3ls import compile_lapbc, compile_o3ls, compile_spc, compile_sparo
from o3ls.benchmarks.real import get_real

# Benchmark suites (paper instances available in QASMBench).
SMALL = [
    "bell_n4", "hs_n4", "qft_n4", "adder_n4", "seca_n11",
    "cat_n22", "wstate_n27", "ising_n26", "knn_n25", "swap_test_n25",
    "multiplier_n15", "dnn_n8", "sqrt_n18",
]
LARGE = ["ising_n34", "knn_n31", "adder_n28", "dnn_n33"]
FULL = SMALL + LARGE

COMPILERS = {
    "SPC": lambda c: compile_spc(c, layout="compact"),
    "SPC-std": lambda c: compile_spc(c, layout="standard"),
    "LAPBC": compile_lapbc,
    "SPARO": compile_sparo,
    "O3LS": compile_o3ls,
}

FIELDS = ("time_steps", "avg_path_length", "path_length", "n_rotations",
          "board_tiles", "logical_error_rate", "space_time_volume",
          "n_qubits", "n_ops", "rotation_time_fraction")


def _task(args):
    name, tag = args
    t0 = time.time()
    try:
        circuit = get_real(name)
        r = COMPILERS[tag](circuit)
        return name, tag, {f: getattr(r, f) for f in FIELDS}, time.time() - t0
    except Exception as exc:  # keep the run alive if one task fails
        return name, tag, {"error": f"{type(exc).__name__}: {exc}"}, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="full", choices=["small", "full"])
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results_real.json")
    args = ap.parse_args()

    names = SMALL if args.suite == "small" else FULL
    from o3ls.benchmarks.real import prefetch
    print("prefetching benchmark files ...", flush=True)
    prefetch(names)  # serial download so parallel workers read complete files
    tasks = [(n, tag) for n in names for tag in COMPILERS]
    print(f"running {len(tasks)} (benchmark,compiler) tasks on {args.procs} procs", flush=True)

    results = {n: {} for n in names}
    t0 = time.time()
    with Pool(processes=args.procs) as pool:
        for name, tag, rec, dt in pool.imap_unordered(_task, tasks):
            results[name][tag] = rec
            if "error" in rec:
                print(f"  [{time.time()-t0:6.0f}s] {name:16s} {tag:8s} ERROR {rec['error']}", flush=True)
            else:
                print(f"  [{time.time()-t0:6.0f}s] {name:16s} {tag:8s} "
                      f"time={rec['time_steps']:7d} tiles={rec['board_tiles']:5d} "
                      f"LER={rec['logical_error_rate']:.3e} ({dt:.0f}s)", flush=True)

    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nwrote {args.out} in {time.time()-t0:.0f}s total\n")
    _summary(results, names)


def _summary(results, names):
    def red(a, b):
        return 100 * (1 - a / b) if b else 0.0

    bases = ["SPC", "SPC-std", "LAPBC", "SPARO"]
    metrics = [("time_steps", "time"), ("avg_path_length", "avg path"),
               ("board_tiles", "space"), ("logical_error_rate", "LER")]
    print("=== O3LS average reductions vs baselines (positive = O3LS better) ===")
    print("baseline".ljust(9) + "".join(lbl.rjust(11) for _, lbl in metrics))
    for base in bases:
        cells = []
        for attr, _ in metrics:
            vals = [red(results[n]["O3LS"][attr], results[n][base][attr])
                    for n in names
                    if base in results[n] and "O3LS" in results[n]
                    and "error" not in results[n][base] and "error" not in results[n]["O3LS"]
                    and results[n][base][attr] > 0]
            cells.append(f"{st.mean(vals):8.1f}%" if vals else "    n/a")
        print(base.ljust(9) + "".join(c.rjust(11) for c in cells))


if __name__ == "__main__":
    main()
