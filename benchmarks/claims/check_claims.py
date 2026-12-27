"""Check freshly compiled RushHour results and explain what they show.

Usage (from benchmarks/plot):
    PYTHONPATH=. python ../claims/check_claims.py <rushhour.csv>

The CSV is a rushhour_sweep output for benchmarks/suite/claims.toml. The
script compares every row with the recorded data, recomputes the space and
time comparison per circuit from the new rows, and prints a report. The
baselines and the FLASQ bound come from the recorded data. Exits non-zero if
a row differs.
"""
import csv
import sys
from collections import Counter, defaultdict

import numpy as np
import plot_paper_eval as E
import plot_paper_pareto as P

# Wall-clock measurements, and the arm label that only the recorded file has.
IGNORED = {"compile_s", "wall_clock_s", "arm"}
BUDGETS = (1.5, 2.0)


def key(row):
    return tuple(sorted((k, v) for k, v in row.items() if k not in IGNORED))


def smallest(front):
    return min(p for p, _ in front)


def fastest(front, budget):
    times = [t for p, t in front if p <= budget]
    return min(times) if times else None


def main(path):
    with open(path) as f:
        new = list(csv.DictReader(f))
    circuits = list(dict.fromkeys(r["circuit"] for r in new))
    old = [r for r in P.rows("rushhour", "base") if r["circuit"] in set(circuits)]
    a, b = Counter(map(key, old)), Counter(map(key, new))
    identical = sum((a & b).values())
    ok = a == b

    fronts = defaultdict(list)
    for r in new:
        if float(r["p_success"]) > P.FEAS:
            fronts[r["circuit"]].append((int(r["phys"]), float(r["t_success_s"])))
    fronts = {c: P.pareto(v) for c, v in fronts.items()}
    invs, _ = P.load()
    baselines = E.baseline_fronts(invs)
    minimum = {c: smallest(P.floor_front(invs[c], False)) for c in circuits}

    print(f"""
=====================================================================
1. Did the compiler produce the same results as in the paper?
=====================================================================
Each row is one operating point: one circuit, compiled for one chip
layout and code distance, with its size, run time, and success
probability. Everything except compile time is deterministic, so every
row should be identical to the recorded one.

  recompiled rows: {len(new)}    recorded rows: {len(old)}    identical: {identical}
  result: {"PASS, all rows are identical" if ok else "FAIL, some rows differ"}

=====================================================================
2. Space: does RushHour run on smaller chips?   (paper: Section 8.1)
=====================================================================
Chip sizes are relative to the physical minimum, the smallest chip on
which even an idealized machine could run the circuit. The last column
says how much larger the smallest baseline chip is than RushHour's.

  circuit             RushHour   best baseline         larger by""")
    smaller, ratios = 0, []
    for c in circuits:
        own = smallest(fronts[c])
        size, system = min((smallest(f[c]), s) for s, f in baselines.items() if f.get(c))
        ratios.append(size / own)
        smaller += own < size
        print(f"  {c:18s} {own / minimum[c]:8.2f}x  {size / minimum[c]:6.2f}x "
              f"{system:12s} {size / own:7.2f}x")
    print(f"""
  RushHour runs on a smaller chip than every baseline on {smaller} of {len(circuits)}
  circuits. The paper reports 30 of 35 for the full suite (86%). The five
  exceptions there include cdkm_n16, hhl_n12, and vqe_real_amp_n32.

=====================================================================
3. Time: is RushHour faster on small chips?   (paper: Section 8.2)
=====================================================================
Both systems get the same number of physical qubits, 1.5x or 2x the
physical minimum. The value is the time to a successful run of the best
baseline divided by RushHour's, so 2.0x means twice as fast.
"only RushHour" means that no baseline fits on the chip, and "none" means
that no system fits.

  circuit                   1.5x chip          2x chip""")
    speedups = defaultdict(list)
    for c in circuits:
        cells = []
        for k in BUDGETS:
            own = fastest(fronts[c], k * minimum[c])
            others = [t for f in baselines.values()
                      if (t := fastest(f.get(c, []), k * minimum[c])) is not None]
            if own and others:
                speedups[k].append(min(others) / own)
                cells.append(f"{speedups[k][-1]:.2f}x")
            else:
                cells.append("only RushHour" if own else "only baselines" if others else "none")
        print(f"  {c:18s} {cells[0]:>16s} {cells[1]:>16s}")
    med = {k: (float(np.median(v)), len(v)) for k, v in speedups.items()}
    print(f"""
  Median speedup here:   {med[1.5][0]:.1f}x at 1.5x ({med[1.5][1]} circuits), {med[2.0][0]:.1f}x at 2x ({med[2.0][1]} circuits)
  Paper, all circuits:   7.2x at 1.5x (14 circuits), 2.3x at 2x (34 circuits)

=====================================================================
How to read this
=====================================================================
This run checks the paper's results on 13 of its 35 circuits, the
smallest of each benchmark family. The medians cover fewer circuits than
in the paper, so they are close to the paper's values but not equal.
The per-circuit values should match exactly, because they follow from the
rows checked in step 1. RushHour was compiled on this machine, while the
baselines and the physical minimum come from the recorded data.
On larger chips the advantage shrinks, and PureMagic is often faster.
RushHour is the name of FlexLS in the code.
""")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
