"""Median speedup of FlexLS over the best feasible design (all seven) at chip
budgets of 1.5x, 2x, 3x, 5x each circuit's physical minimum, per Table 2
hardware setting and under slower cultivation. Unbounded cells (only FlexLS
runs) are counted separately, not in the median."""
import math, numpy as np
from collections import defaultdict
import plot_paper_pareto as P, plot_paper_eval as E
from plot_paper_pareto import pareto
invs, _ = P.load()
KS = (1.5, 2.0, 3.0, 5.0)

def table(rh, base, bmin):
    out = []
    for k in KS:
        sp, only = [], 0
        for c in bmin:
            b = k * bmin[c]
            r = [t for p, t in rh.get(c, []) if p <= b]
            bs = [t for fr in base.values() for p, t in fr.get(c, []) if p <= b]
            if r and not bs: only += 1
            elif r and bs: sp.append(min(bs) / min(r))
        out.append(f"{k}x: {np.median(sp):.2f} (n={len(sp)}, FlexLS-only {only})")
    return "  ".join(out)

defaults = (P.T_REACT, P.P_PHYS)
for tr, pp, pm in [(1e-6,1e-3,0),(10e-6,1e-3,0),(100e-6,1e-3,0),(1e-6,5e-4,0),(10e-6,5e-4,0),(100e-6,5e-4,0),(10e-6,1e-3,1e-3),(10e-6,1e-3,2e-3)]:
    P.T_REACT, P.P_PHYS = tr, pp
    rh = {c: pareto(v) for c, v in E._repriced_points(("rushhour", "base"), pm).items()}
    base = E.baseline_fronts(invs)
    das = defaultdict(list)
    for arm in ("compact", "sparse"):
        for c, v in E._repriced_points(("dascot", arm), pm).items(): das[c].extend(v)
    base["DASCOT"] = {c: pareto(v) for c, v in das.items()}
    bmin = {c: f[0][0] for c in invs for f in [P.floor_front(invs[c], False)] if f}
    print(f"t_r={tr*1e6:.0f}us p={pp:g} p_mv={pm:g} | {table(rh, base, bmin)}")
P.T_REACT, P.P_PHYS = defaults
