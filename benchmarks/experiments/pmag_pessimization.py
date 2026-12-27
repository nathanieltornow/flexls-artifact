"""Reprice the RushHour sweep under a pessimized cultivation error.

The sweep charges each magic state the cultivation table's end-to-end error
p_mag(d). A conservative alternative also holds the cultivation volume to the
idle-tile exposure rate: p'_mag = max(p_mag, v_cult(d) * d * p_cyc(d)), as if
every block of cultivation spacetime accrued Clifford-grade error on top of
the selected configuration's own budget. This script replays the committed
sweep artifact under that substitution and reports how far the minimum
feasible chip and the feasible frontier move, per circuit and in aggregate.

The repricing is exact row surgery, no recompilation: each row's total error
exponent becomes eps' = eps + magic_count * (p'_mag - p_mag), success
probability p' = exp(-eps'), feasibility keeps FLASQ's p' > 1/e convention,
and expected time-to-success is wall_clock / p'.
"""

from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "benchmarks/data"
sys.path.insert(0, str(ROOT / "benchmarks/plot"))

import plot_paper_pareto as pricing  # noqa: E402


def pessimized_p_mag(d: int) -> float:
    return max(pricing.p_mag(d), pricing.v_cult(d) * d * pricing.p_cyc(d))


def main() -> None:
    rows = defaultdict(list)
    for r in pricing.rows("rushhour", "base"):
        d = int(r["d"])
        eps = float(r["eps_total"])
        m = float(r["magic_count"])
        eps_new = eps + m * (pessimized_p_mag(d) - pricing.p_mag(d))
        p_new = math.exp(-eps_new)
        rows[r["circuit"]].append({
            "phys": int(r["phys"]),
            "d": d,
            "t_old": float(r["t_success_s"]),
            "old_ok": float(r["p_success"]) > pricing.FEAS,
            "new_ok": p_new > pricing.FEAS,
            "t_new": float(r["wall_clock_s"]) / p_new if p_new > 0.0
            else math.inf,
        })

    ratios, moved, infeasible_circuits, lost_points = [], [], [], []
    print(f"{'circuit':<16} {'old min':>8} {'new min':>8} {'ratio':>7}")
    for circ in sorted(rows):
        old_min = min((r["phys"] for r in rows[circ] if r["old_ok"]),
                      default=None)
        new_min = min((r["phys"] for r in rows[circ] if r["new_ok"]),
                      default=None)
        if new_min is None:
            infeasible_circuits.append(circ)
            print(f"{circ:<16} {old_min:>8} {'--':>8} {'inf':>7}")
            continue
        ratio = new_min / old_min
        ratios.append(ratio)
        if new_min != old_min:
            moved.append((circ, old_min, new_min))
        print(f"{circ:<16} {old_min:>8} {new_min:>8} {ratio:>6.4f}x")

        front = set(pricing.pareto(
            [(r["phys"], r["t_old"]) for r in rows[circ] if r["old_ok"]]))
        for r in sorted(rows[circ], key=lambda r: r["phys"]):
            if (r["phys"], r["t_old"]) in front and not r["new_ok"]:
                lost_points.append((circ, r["phys"], r["d"]))

    ratios.sort()
    print()
    print(f"circuits feasible under p'_mag: {len(ratios)}/{len(rows)}"
          + (f" (lost: {', '.join(infeasible_circuits)})"
             if infeasible_circuits else ""))
    print(f"min-chip ratio: max {max(ratios):.2f}x ({max(ratios):.4f}), "
          f"median {ratios[len(ratios) // 2]:.2f}x")
    print(f"circuits whose minimum chip moves: {len(moved)}"
          + "".join(f"\n  {c}: {o} -> {n}" for c, o, n in moved))
    print(f"old-frontier points now infeasible: {len(lost_points)}"
          + "".join(f"\n  {c} @{p} (d={d})" for c, p, d in lost_points))


if __name__ == "__main__":
    main()
