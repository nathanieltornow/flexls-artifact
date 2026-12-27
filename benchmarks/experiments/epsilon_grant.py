"""Grant every baseline its infeasible operating points and remeasure the gap.

Part of the chip-size sweep's advantage comes from budgets where RushHour is
the only feasible system: under FLASQ's p > 1/e convention no baseline design
fits the chip at all, and the time ratio is unbounded. This experiment removes
that convention for the baselines only. Every baseline design keeps its
operating points past the cutoff, priced at the same expected time-to-success
formula the pipeline already uses -- T = wall_clock / p = W * e^eps, which
continues smoothly through eps = 1 -- while RushHour keeps only its normally
feasible points. The remaining gap is then a statement about compilation
quality, not about the feasibility rule.

The grid mirrors the advantage figure: chip budgets are geomspace multiples
of each circuit's physical minimum (the FLASQ floor's leanest point), and a
budget is RushHour-only when RushHour has a feasible point within it and no
baseline does under normal rules. At each such (circuit, budget) cell the
reported ratio is the best granted-baseline time over RushHour's. A second
aggregate evaluates one cell per circuit, at RushHour's minimum feasible
chip. The cutoff is removed by zeroing the pricing module's FEAS global,
which every front builder and loader reads at call time.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/plot"))

import plot_paper_eval as eval_plot  # noqa: E402
import plot_paper_pareto as pricing  # noqa: E402

BASELINES = ("TACO", "DASCOT", "Litinski", "O3LS", "LSQCA", "PureMagic",
             "liblsqecc")


def best_t(front, budget):
    vals = [t for p, t in front if p <= budget]
    return min(vals) if vals else None


def best_baseline_t(base, circ, budget):
    vals = [best_t(base[n][circ], budget) for n in BASELINES
            if circ in base.get(n, {})]
    vals = [v for v in vals if v is not None]
    return min(vals) if vals else None


def measure() -> dict:
    """The granted-baseline gaps: ``cells`` is one ratio per RushHour-only
    (circuit, chip budget) cell of the advantage grid, ``min_chip`` one per
    circuit at RushHour's minimum feasible chip, and ``unpriced`` counts the
    cells where not even a granted design fits the budget."""
    invs, rh_fronts = pricing.load()
    bound_min = {c: pricing.floor_front(invs[c], False)[0][0] for c in invs}
    base_normal = eval_plot.baseline_fronts(invs)

    # Both modules hold a FEAS binding: the front builders read the pricing
    # module's global, plot_paper_eval's DASCOT loader its own copy. Restore
    # them afterwards: an importer of this module keeps using both.
    feas = (pricing.FEAS, eval_plot.FEAS)
    try:
        pricing.FEAS = 0.0
        eval_plot.FEAS = 0.0
        base_granted = eval_plot.baseline_fronts(invs)
    finally:
        pricing.FEAS, eval_plot.FEAS = feas

    ks = np.geomspace(1.0, 5.0, 60)
    cell_ratios, cells_unpriced = [], 0
    for c in sorted(invs):
        rf = rh_fronts.get(c)
        if not rf:
            continue
        for k in ks:
            budget = k * bound_min[c]
            rh_t = best_t(rf, budget)
            if rh_t is None or best_baseline_t(base_normal, c, budget):
                continue
            granted = best_baseline_t(base_granted, c, budget)
            if granted is None:
                cells_unpriced += 1
                continue
            cell_ratios.append(granted / rh_t)

    min_chip_ratios = []
    for c in sorted(invs):
        rf = rh_fronts.get(c)
        if not rf:
            continue
        budget = rf[0][0]
        if best_baseline_t(base_normal, c, budget):
            continue
        granted = best_baseline_t(base_granted, c, budget)
        if granted is not None:
            min_chip_ratios.append(granted / best_t(rf, budget))
    return {"cells": np.array(cell_ratios), "unpriced": cells_unpriced,
            "min_chip": np.array(min_chip_ratios)}


def main() -> None:
    m = measure()
    cells, min_chip = m["cells"], m["min_chip"]
    print(f"RushHour-only cells: {len(cells)}"
          + (f" (+{m['unpriced']} with no granted design in budget)"
             if m["unpriced"] else ""))
    print(f"granted-baseline gap per cell: median "
          f"{np.median(cells):.1f}x, max {cells.max():.1f}x")
    print(f"at RushHour's minimum chip ({len(min_chip)} circuits): "
          f"median {np.median(min_chip):.1f}x, "
          f"max {min_chip.max():.0f}x")


if __name__ == "__main__":
    main()
