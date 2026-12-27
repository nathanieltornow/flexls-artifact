import math, numpy as np
import plot_paper_pareto as P, plot_paper_eval as E
for target in [math.exp(-1), 0.9, 0.99]:
    P.FEAS = E.FEAS = target
    invs, rh = P.load(); base = E.baseline_fronts(invs)
    bm = {c: P.floor_front(invs[c], False) for c in invs}
    bm = {c: f[0][0] for c, f in bm.items() if f}
    print(f"\n== P>={target:.3f}: circuits with a feasible bound {len(bm)}")
    for k in (1.5, 2.0, 3.0, 5.0):
        sp, only, rcount = [], 0, 0
        for c in bm:
            b = k * bm[c]
            r = [t for p, t in rh.get(c, []) if p <= b]
            bs = [t for fr in base.values() for p, t in fr.get(c, []) if p <= b]
            if r: rcount += 1
            if r and not bs: only += 1
            if r and bs: sp.append(min(bs) / min(r))
        print(f"  {k}x: FlexLS runs {rcount}, FlexLS-only {only}, median speedup vs best feasible {np.median(sp) if sp else float('nan'):.2f} (n={len(sp)})")
