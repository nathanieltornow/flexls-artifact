import numpy as np
from collections import defaultdict
import plot_paper_pareto as ppa
import plot_paper_eval as E
from plot_paper_pareto import pareto
invs, _ = ppa.load()
for tr, pp, pm in [(10e-6, 1e-3, 0.0), (10e-6, 5e-4, 0.0), (1e-6, 5e-4, 0.0), (10e-6, 1e-3, 2e-3)]:
    ppa.T_REACT, ppa.P_PHYS = tr, pp
    rh = {c: pareto(v) for c, v in E._repriced_points(("rushhour", "base"), pm).items()}
    base = E.baseline_fronts(invs)
    bmin = {c: ppa.floor_front(invs[c], False)[0][0] for c in invs}
    rk = {c: (rh[c][0][0] / bmin[c] if c in rh else float('inf')) for c in invs}
    best = {}
    for n in E.SENSITIVITY_SYSTEMS:
        if n == "DASCOT": continue
        f = base.get(n, {})
        best[n] = {c: (f[c][0][0] / bmin[c] if c in f else float('inf')) for c in invs}
    bn = min(best, key=lambda n: max(best[n].values()))
    worst = sorted(rk, key=rk.get)[-3:]
    print(f"\ntr={tr*1e6:.0f}us p={pp:g} pm={pm:g}: FlexLS suite cover {max(rk.values()):.2f} (median {np.median(list(rk.values())):.2f}); "
          f"best baseline {bn} cover {max(best[bn].values()):.2f} (median {np.median(list(best[bn].values())):.2f})")
    for c in worst:
        print(f"   FlexLS binding {c}: FlexLS {rk[c]:.2f}  {bn} {best[bn][c]:.2f}  q={invs[c][0]} M={invs[c][1]}")
    print("   per-circuit median FlexLS/best-baseline min chip:",
          round(float(np.median([rk[c] / min(b[c] for b in best.values()) for c in invs])), 2),
          " circuits where FlexLS is smaller:", sum(rk[c] < min(b[c] for b in best.values()) for c in invs))
ppa.T_REACT, ppa.P_PHYS = 10e-6, 1e-3
