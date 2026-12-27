"""Reproduce all figures and print the headline reduction table.

Usage:
    python evaluation/run_all.py            # full suite + all figures
    python evaluation/run_all.py --quick    # smaller suite, faster
"""

from __future__ import annotations

import os as _os
_os.environ.setdefault("FIG_DIR", _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "figures"))

import argparse
import statistics as st

from harness import SUITE, reduction, run_suite

import fig_alpha
import fig_ablation
import fig_comparisons
import fig_sweet_spot

QUICK = ["adder_n4", "bell_n4", "qft_n4", "ising_n26", "knn_n25", "swap_test_n25"]


def headline_table(results):
    """Print average O3LS reductions vs each baseline."""
    bases = ["SPC", "SPC-std", "LAPBC", "SPARO"]
    metrics = [
        ("time_steps", "time"),
        ("avg_path_length", "avg path"),
        ("board_tiles", "space"),
        ("logical_error_rate", "LER"),
    ]
    print("\n=== O3LS average reductions (positive = O3LS better) ===")
    header = "baseline".ljust(9) + "".join(label.rjust(11) for _, label in metrics)
    print(header)
    for base in bases:
        cells = []
        for attr, _ in metrics:
            vals = [
                reduction(getattr(results[n]["O3LS"], attr), getattr(results[n][base], attr))
                for n in results
                if getattr(results[n][base], attr) > 0
            ]
            cells.append(f"{st.mean(vals):9.1f}%")
        print(base.ljust(9) + "".join(c.rjust(11) for c in cells))
    print("\nPaper targets: vs SPC compact time 36.07%, LER 43.11%; vs SPC standard time 24.76%,")
    print("LER 44.98%; vs LAPBC time 35.10%; space vs sparse 46.7%, vs standard 28.0%.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="use a smaller benchmark suite")
    ap.add_argument("--no-figures", action="store_true", help="only print the table")
    args = ap.parse_args()

    names = QUICK if args.quick else SUITE
    print(f"Compiling {len(names)} benchmarks with 5 compilers ...")
    results = run_suite(names)
    headline_table(results)

    if args.no_figures:
        return
    print("\nGenerating figures ...")
    fig_comparisons.make(results, names)
    fig_ablation.make(names=[n for n in names if n not in ("bell_n4",)])
    fig_alpha.make()
    fig_sweet_spot.make_figure()
    fig_sweet_spot.make_sweet_spot_line()
    print("Figures written to figures/")


if __name__ == "__main__":
    main()
