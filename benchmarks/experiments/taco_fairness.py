"""Run and summarize matched-pricing sensitivities for the TACO baseline."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import nwqec

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("RUSHHOUR_DATA") or ROOT / "benchmarks/data")
PLOT = ROOT / "benchmarks/plot"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PLOT))

import plot_paper_pareto as pareto_plot  # noqa: E402
from paper_plotting import (  # noqa: E402
    COLORS,
    direction_indicator,
    figsize,
    save,
    setup,
)

from benchmarks.run.run_taco import (  # noqa: E402
    COST,
    DS,
    MAGIC,
    _matched_problem,
    critical_paths,
    cultivation_occupancy,
    matched_schedule,
)

setup(latex=False)

ARMS = {
    "preloaded": {"preloaded": True},
    "pooled": {"pooled": True},
    "reaction-released": {"reaction_released": True},
    "k<=16": {"large_k": True},
    "combined": {
        "preloaded": True,
        "pooled": True,
        "reaction_released": True,
        "large_k": True,
    },
    # A global pool can enforce static partitions. Include that policy in the
    # combined arm so the optimistic envelope cannot lose from greedy sharing.
    "combined-partitioned": {
        "preloaded": True,
        "reaction_released": True,
        "large_k": True,
    },
}
ORDER = ["legacy", "matched", "preloaded", "pooled",
         "reaction-released", "k<=16", "combined"]
LABELS = {
    "legacy": "Legacy",
    "matched": "Matched",
    "preloaded": "Preloaded",
    "pooled": "Pooled",
    "reaction-released": "Reaction\nreleased",
    "k<=16": r"$k\leq16$",
    "combined": "Combined",
}
THEME = {
    "circuits": {"color": "#8C8C8C", "marker": "o", "linestyle": ""},
    "summary": {"color": COLORS[0], "marker": "D", "linestyle": "-"},
}


def _compile(task):
    spec, root, occupancy, arms = task
    started = time.perf_counter()
    circuit = nwqec.load_qasm(str(Path(root) / spec["path"]))
    reduced = nwqec.to_clifford_reduction(circuit)
    qasm = reduced.to_qasm_str()
    n = reduced.num_qubits()
    problem = _matched_problem(qasm, n)
    _crit, counts = critical_paths(qasm, n, COST)
    n_magic = sum(counts.get(g, 0) for g in MAGIC)
    reaction_cost = {
        gate: (a, b + (10.0 if gate in MAGIC else 0.0))
        for gate, (a, b) in COST.items()
    }
    reaction_critical, _ = critical_paths(qasm, n, reaction_cost)

    rows = []
    for arm in arms:
        options = ARMS[arm]
        ks = (1, 2, 4, 8, 12, 16) if options.get("large_k") else (1, 2, 3, 4)
        for d_index, d in enumerate(DS):
            if d < 5 and n_magic:
                continue
            period = d * occupancy[d]
            magic_duration = COST["t"][0] * d + COST["t"][1]
            producer_counts = ((0,) if n_magic == 0 else
                               range(1, math.ceil(period / magic_duration) + 1))
            for k in ks:
                for producers in producer_counts:
                    released = options.get("reaction_released", False)
                    cycles, busy = matched_schedule(
                        qasm, n, d, k, producers, occupancy[d],
                        reaction_cycles=0.0 if released else 10.0,
                        preloaded=options.get("preloaded", False),
                        pooled=options.get("pooled", False), problem=problem)
                    if released:
                        cycles = max(cycles, float(reaction_critical[d_index]))
                    rows.append({
                        "arm": arm,
                        "circuit": spec["name"],
                        "n": n,
                        "d": d,
                        "k": k,
                        "producers_per_block": producers,
                        "factory_tiles": k * producers,
                        "cycles": round(cycles, 1),
                        "busy_cycles": round(busy, 1),
                        "n_magic": n_magic,
                    })
    elapsed = time.perf_counter() - started
    return rows, f"  {spec['name']}: {elapsed:.1f}s"


def generate(suite: Path, output: Path, jobs: int, arms: list[str],
             append: bool) -> None:
    manifest = tomllib.loads(suite.read_text())
    root = Path(os.environ.get("CIRCUIT_ROOT", manifest["circuit_root"]))
    tasks = [(spec, str(root), cultivation_occupancy(), arms)
             for spec in manifest["circuit"]]
    fields = ["arm", "circuit", "n", "d", "k", "producers_per_block",
              "factory_tiles", "cycles", "busy_cycles", "n_magic"]
    executor = ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else None
    results = executor.map(_compile, tasks) if executor else map(_compile, tasks)
    with output.open("a" if append else "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not append:
            writer.writeheader()
        for rows, status in results:
            writer.writerows(rows)
            f.flush()
            print(status, file=sys.stderr)
    if executor:
        executor.shutdown()


def _legacy_geometry():
    geometry = {}
    path = DATA / "taco_legacy.csv"
    with path.open() as f:
        for row in csv.DictReader(f):
            key = (int(row["d"]), int(row["k"]), 0)
            value = (float(row["routed_cycles"]), float(row["n_magic"]),
                     float(row["meas_depth"]), int(row["n"]),
                     float(row["routed_busy_cycles"]), -1)
            geometry.setdefault(row["circuit"], {})[key] = value
    return geometry


def _variant_geometry(path: Path):
    geometry = {arm: {} for arm in ARMS}
    with path.open() as f:
        for row in csv.DictReader(f):
            arm, circuit = row["arm"], row["circuit"]
            key = (int(row["d"]), int(row["k"]),
                   int(row["producers_per_block"]))
            value = (float(row["cycles"]), float(row["n_magic"]), 0.0,
                     int(row["n"]), float(row["busy_cycles"]),
                     int(row["factory_tiles"]))
            geometry[arm].setdefault(circuit, {})[key] = value
    return geometry


def _union_geometry(*geometries):
    out = {}
    for geometry in geometries:
        for circuit, points in geometry.items():
            target = out.setdefault(circuit, {})
            for (d, k, _), value in points.items():
                target[(d, k, len(target))] = value
    return out


def _matched_ratio(base_front, rushhour_front):
    ratios = []
    for physical, time_to_success in base_front:
        covered = [time for qubits, time in rushhour_front if qubits <= physical]
        if covered:
            ratios.append(time_to_success / min(covered))
    return float(np.median(ratios)) if ratios else None


def summarize(raw: Path, summary: Path, figure_dir: Path) -> None:
    _invariants, rushhour = pareto_plot.load()
    variants = _variant_geometry(raw)
    missing = [arm for arm in ARMS if not variants[arm]]
    if missing:
        raise ValueError(f"raw data is missing arms: {', '.join(missing)}")
    matched_path = DATA / "taco.csv"
    if not matched_path.exists():
        raise FileNotFoundError(f"matched TACO data not found: {matched_path}")
    matched = pareto_plot.load_taco()
    geometries = {
        "legacy": _legacy_geometry(),
        "matched": matched,
        **variants,
    }
    geometries["pooled"] = _union_geometry(matched, variants["pooled"])
    geometries["combined"] = _union_geometry(
        variants["combined"], variants["combined-partitioned"])
    ratios = {}
    rows = []
    for arm in ORDER:
        values = []
        for circuit, rh_front in rushhour.items():
            front = pareto_plot.taco_front(circuit, geometries[arm])
            ratio = _matched_ratio(front, rh_front)
            if ratio is not None:
                values.append((circuit, ratio))
        ratios[arm] = values
        numbers = np.asarray([ratio for _, ratio in values])
        rows.append({
            "arm": arm,
            "circuits": len(numbers),
            "median_ratio": float(np.median(numbers)),
            "q1_ratio": float(np.quantile(numbers, 0.25)),
            "q3_ratio": float(np.quantile(numbers, 0.75)),
            "rushhour_leads": int(np.sum(numbers > 1.0)),
            "hypothesis": (float(np.median(numbers)) >= 1.5
                           and int(np.sum(numbers > 1.0)) >= 30),
            "kill": (float(np.median(numbers)) < 1.25
                     or int(np.sum(numbers > 1.0)) < 28),
        })

    with summary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'arm':<18} {'median':>7} {'IQR':>15} {'RH leads':>9}")
    for row in rows:
        iqr = f"{row['q1_ratio']:.2f}-{row['q3_ratio']:.2f}"
        print(f"{row['arm']:<18} {row['median_ratio']:>6.2f}x {iqr:>15} "
              f"{row['rushhour_leads']:>6}/{row['circuits']}")
    weakest = min(rows, key=lambda r: r["median_ratio"])
    print(f"\nweakest arm: {weakest['arm']} at "
          f"{weakest['median_ratio']:.2f}x median")
    print(f"kill criterion triggered: {any(r['kill'] for r in rows)}")
    print(f"wrote {summary}")

    fig, ax = plt.subplots(figsize=figsize("double-column"))
    rng = np.random.default_rng(0)
    for x, arm in enumerate(ORDER):
        values = np.asarray([ratio for _, ratio in ratios[arm]])
        jitter = rng.uniform(-0.16, 0.16, len(values))
        ax.scatter(x + jitter, values, s=7, alpha=0.28,
                   color=THEME["circuits"]["color"],
                   marker=THEME["circuits"]["marker"], linewidths=0)
        median = np.median(values)
        q1, q3 = np.quantile(values, [0.25, 0.75])
        ax.errorbar(x, median, yerr=[[median - q1], [q3 - median]],
                    color=THEME["summary"]["color"],
                    marker=THEME["summary"]["marker"], capsize=2.5,
                    linewidth=1.4, zorder=4)
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=0.8)
    ax.axhline(1.5, color="#CC6677", linestyle="--", linewidth=0.8,
               label=r"hypothesis: $1.5\times$")
    ax.set_xticks(range(len(ORDER)), [LABELS[arm] for arm in ORDER])
    ax.set_yscale("log")
    ax.set_ylabel(r"TACO/RushHour matched time [$\times$]")
    ax.legend(frameon=False, loc="upper right")
    direction_indicator(ax, "up", "RushHour faster")
    indicator = ax.texts[-1]
    indicator.set(position=(0.01, 0.98), rotation=0,
                  horizontalalignment="left")
    os.environ["FIG_DIR"] = str(figure_dir)
    save(fig, "taco-fairness-sensitivity")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path,
                        default=ROOT / "benchmarks/suite/paper.toml")
    parser.add_argument("--raw", type=Path,
                        default=ROOT / "benchmarks/data/taco_fairness_sensitivity.csv")
    parser.add_argument("--summary", type=Path,
                        default=ROOT / "benchmarks/data/taco_fairness_summary.csv")
    parser.add_argument("--figure-dir", type=Path,
                        default=ROOT / "figures")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--arms", nargs="+", choices=ARMS,
                        default=list(ARMS))
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if (not args.summarize_only and not args.append
            and set(args.arms) != set(ARMS)):
        parser.error("an arm subset requires --append with an existing dataset")
    if not args.summarize_only:
        generate(args.suite, args.raw, args.jobs, args.arms, args.append)
    summarize(args.raw, args.summary, args.figure_dir)


if __name__ == "__main__":
    main()
