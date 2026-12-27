"""Slower cultivation for FlexLS only: each operating point at distance d is
priced with the schedule its own layout produced under an occupancy class
`shift` classes slower (e.g. 3 -> 9 rounds at d=13). Baselines keep their
nominal production, so the comparison is conservative for FlexLS."""
import math, numpy as np
from collections import defaultdict
import plot_paper_pareto as P, plot_paper_eval as E, emit_numbers as N
from plot_paper_pareto import pareto, rows

CLASSES = [(15, 17, 19, 21), (13,), (11,), (9,), (7,), (5,), (3,)]
cls_of = {d: i for i, ds in enumerate(CLASSES) for d in ds}
rep = {i: ds[-1] for i, ds in enumerate(CLASSES)}  # row d that carries the class's schedule
sched = {}
for r in rows("rushhour", "base"):
    sched[(r["circuit"], r["selector"], r["bbox_n"], r["bbox_m"], int(r["d"]))] = r

def price(r_src, d, occ_src_rounds):
    m = float(r_src["magic_count"]); tr = P.T_REACT / (d * P.T_CYC)
    span = float(r_src["timespan"])
    if span <= 0: return None
    steps = max(float(r_src["timesteps"]), tr * float(r_src["meas_depth"]))
    stretch = steps / span
    eps = d * P.p_cyc(d) * (float(r_src["idle_blocks"]) * stretch + float(r_src["merge_blocks"]) + m * tr
                            + float(r_src["motion_blocks"])) + P.p_mag(d) * m
    p = math.exp(-eps)
    if p <= P.FEAS: return None
    a, b = int(r_src["bbox_n"]), int(r_src["bbox_m"])
    return 2 * (a * (d + 1) - 1) * (b * (d + 1) - 1) - 1, P.T_CYC * d * steps / p

invs, rh0 = P.load(); base = E.baseline_fronts(invs)
bound_min = {c: P.floor_front(invs[c], False)[0][0] for c in invs}
for shift in (0, 1, 2, 3, 4):
    pts = defaultdict(list); occ_ratio = []
    for (c, sel, bn, bm, d), r in sched.items():
        ci = cls_of[d] + shift
        if ci >= len(CLASSES): continue
        src = sched.get((c, sel, bn, bm, rep[ci]))
        if src is None: continue
        occ_ratio.append(P.occ_rounds(rep[ci]) / P.occ_rounds(d))
        x = price(src, d, None)
        if x: pts[c].append(x)
    rh = {c: pareto(v) for c, v in pts.items()}
    print(f"\n== shift {shift}: cultivation occupancy x{np.median(occ_ratio):.1f} median; FlexLS covers {len(rh)}")
    for k in (1.5, 2.0, 3.0, 5.0):
        sp = []
        for c in invs:
            b = k * bound_min[c]
            r_ = [t for p, t in rh.get(c, []) if p <= b]
            bs = [t for fr in base.values() for p, t in fr.get(c, []) if p <= b]
            if r_ and bs: sp.append(min(bs) / min(r_))
        print(f"  speedup vs best feasible at {k}x: {np.median(sp):.2f} (n={len(sp)})")
