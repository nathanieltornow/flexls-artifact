#!/usr/bin/env python3
"""Derive src/data/cultivation_table.tsv from the vendored cultivation data.

Reads benchmarks/data-static/cultivation_simulation_summary.csv (FLASQ
reference data, Qualtran PR #1842; see benchmarks/data-static/README.md) and
selects one cultivation configuration for (P_PHYS, TARGET_P_CULT), mirroring
the reference `find_best_cultivation_parameters`:

  1. Round P_PHYS up to the smallest tabulated error rate
     >= P_PHYS * SLACK_FACTOR (0.995 absorbs float rounding of grid points).
  2. Per cultivation distance d1 in {3, 5}: drop rows with p_cult == 0 or
     high_10 / low_10 > UNCERTAINTY_CUTOFF (unconverged simulation points),
     sort by gap, and keep only rows on the running minimum of p_cult
     (monotone cummin; finite-sample noise removal).
  3. Per d1, take the row with the largest p_cult still below TARGET_P_CULT;
     across d1, take the one with the smaller expected_volume.

The chosen row's `expected_volume` (physical qubit-cycles per kept T state)
and `t_gate_cultivation_error_rate` (p_mag; already 2x the S-state estimate
per Gidney-Jones-Shutty Assumption 1) then price every code distance d:

  vcult_factor(d)     = expected_volume / (2 * (d+1)^2 * d)   [blocks per T]
  occupancy_rounds(d) = max(2, round-half-up(vcult_factor(d)))

To re-derive for another operating point, change P_PHYS / TARGET_P_CULT (the
target is the per-T error budget; the repo's paper convention is p_mag = 1e-6,
see benchmarks/suite/paper.toml) and re-run:

    uv run --with pandas python tools/derive_cultivation_table.py
"""

import math
import os

import pandas as pd

P_PHYS = 1e-3
TARGET_P_CULT = 1e-6
SLACK_FACTOR = 0.995
UNCERTAINTY_CUTOFF = 100.0
DISTANCES = range(3, 22, 2)

ROOT = os.path.join(os.path.dirname(__file__), "..")
CSV = os.path.join(ROOT, "benchmarks", "data-static", "cultivation_simulation_summary.csv")
OUT = os.path.join(ROOT, "src", "data", "cultivation_table.tsv")


def regularized(df: pd.DataFrame, error_rate: float, d1: int) -> pd.DataFrame:
    sub = df[(df["error_rate"].round(8) == round(error_rate, 8)) & (df["cultivation_distance"] == d1)]
    sub = sub[sub["t_gate_cultivation_error_rate"] != 0]
    sub = sub[(sub["high_10"] / sub["low_10"]) <= UNCERTAINTY_CUTOFF]
    sub = sub.sort_values("gap")
    keep = sub["t_gate_cultivation_error_rate"] == sub["t_gate_cultivation_error_rate"].cummin()
    return sub[keep]


def best_row(df: pd.DataFrame) -> pd.Series:
    rates = sorted(df["error_rate"].round(8).unique())
    matched = min(r for r in rates if r >= P_PHYS * SLACK_FACTOR)
    candidates = []
    for d1 in (3, 5):
        reg = regularized(df, matched, d1)
        reg = reg[reg["t_gate_cultivation_error_rate"] < TARGET_P_CULT]
        if not reg.empty:
            candidates.append(reg.loc[reg["t_gate_cultivation_error_rate"].idxmax()])
    if not candidates:
        raise SystemExit(f"no cultivation row with p_cult < {TARGET_P_CULT} at p_phys {matched}")
    return min(candidates, key=lambda r: r["expected_volume"])


def main() -> None:
    df = pd.read_csv(CSV)
    row = best_row(df)
    volume = float(row["expected_volume"])
    p_mag = float(row["t_gate_cultivation_error_rate"])
    lines = [
        f"# Derived by tools/derive_cultivation_table.py from "
        f"benchmarks/data-static/cultivation_simulation_summary.csv",
        f"# p_phys={P_PHYS:g} target_p_cult={TARGET_P_CULT:g} -> cultivation_distance="
        f"{int(row['cultivation_distance'])} gap={row['gap']:g} "
        f"expected_volume={volume!r} p_mag={p_mag!r}",
        "d\tvcult_factor\tp_mag\toccupancy_rounds",
    ]
    for d in DISTANCES:
        vf = volume / (2 * (d + 1) ** 2 * d)
        occ = max(2, math.floor(vf + 0.5))
        lines.append(f"{d}\t{vf:.12e}\t{p_mag:.12e}\t{occ}")
    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {OUT}")
    for line in lines[3:]:
        print(line)


if __name__ == "__main__":
    main()
