"""Exact per-distance repricing of the reaction-honest PureMagic replay,
through the shipped puremagic_front conventions (plot_paper_pareto), with
L'(d) and the stall/reaction exposure evaluated at each distance rather
than at one class representative.

Point pricing per (circuit, omega, cult, d), d matched to occ_rounds(d):
  l       = L'(d)                       (>= max(raw, t_r*meas_depth); asserted)
  s_cliff = occ_stretch(d) [+ m*t_r(d) when --react]
  p       = exp(-(p_cyc(d)*d*s_cliff + p_mag(d)*m));  feasible iff p > 1/e
  point   = (phys_near_square(tiles, d), T_CYC*d*l/p)

Outputs matched-T_succ medians vs the shipped RushHour fronts (pooled and
per-omega), PM-ahead counts, family splits, min-chip / logical-volume /
qubit-seconds summary medians, and the bound-gap product.
"""
import csv, math, statistics, sys

import numpy as np

from pathlib import Path as _P
_R = _P(__file__).resolve().parent
sys.path.insert(0, str(_R.parents[1] / "benchmarks" / "plot"))
import plot_paper_pareto as pp  # noqa: E402
import plot_paper_eval as pe  # noqa: E402
from plot_paper_pareto import (T_CYC, T_REACT, FEAS, p_cyc, p_mag,  # noqa: E402
                               phys_near_square, pareto, occ_rounds, DS)

WITH_REACT = "--react" in sys.argv

SIDE = str(_R / "replay_med.csv")
rows = list(csv.DictReader(open(SIDE)))

# designs[circuit] -> list of (omega, point) over all (omega, cult, d)
pts_all = {}
for r in rows:
    c, o = r["circuit"], r["omega"]
    d = int(r["d"])
    assert occ_rounds(d) == int(r["cult"]), (r["cult"], d)
    t_r = T_REACT / (d * T_CYC)
    m = float(r["t_gates"])
    md = float(r["meas_depth"])
    lraw = float(r["lraw_med"])
    l = float(r["lp_med"])
    assert l >= lraw - 1e-6 and l >= t_r * md - 1e-6, (c, o, d, l, lraw, t_r * md)
    s_cliff = float(r["occ_stretch_med"]) + (m * t_r if WITH_REACT else 0.0)
    p = math.exp(-(p_cyc(d) * d * s_cliff + p_mag(d) * m))
    if p <= FEAS:
        continue
    tiles = int(r["tiles"])
    pts_all.setdefault(c, []).append(
        (o, (phys_near_square(tiles, d), T_CYC * d * l / p)))


def fronts(omega=None):
    return {c: pareto([pt for o, pt in v if omega is None or o == omega])
            for c, v in pts_all.items()}


invs, rh_fronts = pp.load()

ADDERS = ("cdkm", "modadd")
ARITH = ("cdkm", "modadd", "draper", "rgmult")
# T-heavy: top half of the suite by T-count fraction of total products is
# fuzzy; use T-density = t_gates / (q * meas_depth)?  Keep it simple and
# reportable: circuits whose T count exceeds the suite median T count per
# qubit (t_gates / q).
tq = {}
for r in rows:
    tq[r["circuit"]] = float(r["t_gates"]) / float(r["n_qubits"])
t_med = statistics.median(sorted(tq.values()))
T_HEAVY = {c for c, v in tq.items() if v > t_med}


def report(name, front_map):
    ratios = {}
    for c in sorted(invs):
        f = front_map.get(c)
        if not f or c not in rh_fronts:
            continue
        rr = pe.matched_ratio(f, rh_fronts[c])
        if rr is not None:
            ratios[c] = rr
    if not ratios:
        print(f"  {name}: no feasible circuits")
        return {}
    v = np.array(sorted(ratios.values()))
    wins = [c for c, x in ratios.items() if x < 1.0]
    print(f"  {name}: n={len(v)} median {np.median(v):.3f}x "
          f"geomean {np.exp(np.mean(np.log(v))):.3f}x PM-ahead {len(wins)}"
          + (f" ({','.join(sorted(wins))})" if wins else ""))
    for fam, sel in (("adders(cdkm,modadd)", ADDERS), ("arith", ARITH)):
        fr = {c: x for c, x in ratios.items()
              if any(c.startswith(a) for a in sel)}
        if fr:
            fv = np.array(sorted(fr.values()))
            print(f"    {fam}: n={len(fv)} median {np.median(fv):.3f}x")
    th = {c: x for c, x in ratios.items() if c in T_HEAVY}
    tl = {c: x for c, x in ratios.items() if c not in T_HEAVY}
    for lab, fr in (("T-heavy", th), ("T-light", tl)):
        if fr:
            fv = np.array(sorted(fr.values()))
            print(f"    {lab}: n={len(fv)} median {np.median(fv):.3f}x")
    return ratios


print(f"=== exact per-d repricing (eps_react fold: {WITH_REACT}) ===")
pooled = fronts(None)
ratios = report("pooled", pooled)
for o in ("1", "2", "inf"):
    report(f"omega={o}", fronts(o))

# ---- summary-row quantities (vs RushHour, shipped conventions) ----
rh_min_chip = {c: f[0][0] for c, f in rh_fronts.items()}
chip = [pooled[c][0][0] / rh_min_chip[c] for c in pooled
        if pooled[c] and c in rh_min_chip]
print(f"  min-chip ratio: median {np.median(chip):.3f} (n={len(chip)})")

# logical volume: RushHour bbox*timespan (raw) vs PM tiles*L' and tiles*Lraw
rh_vol = {}
for r in pe.load_rows("rushhour", "base"):
    if float(r["p_success"]) <= pp.FEAS:
        continue
    v = int(r["bbox_patches"]) * float(r["timespan"])
    c = r["circuit"]
    if c not in rh_vol or v < rh_vol[c]:
        rh_vol[c] = v
pm_vol_lp, pm_vol_raw = {}, {}
for r in rows:
    c = r["circuit"]
    v_lp = int(r["tiles"]) * float(r["lp_med"])
    v_raw = int(r["tiles"]) * float(r["lraw_med"])
    if c not in pm_vol_lp or v_lp < pm_vol_lp[c]:
        pm_vol_lp[c] = v_lp
    if c not in pm_vol_raw or v_raw < pm_vol_raw[c]:
        pm_vol_raw[c] = v_raw
for lab, pv in (("L' (stretched)", pm_vol_lp), ("raw L", pm_vol_raw)):
    lv = [pv[c] / rh_vol[c] for c in pv if c in rh_vol]
    print(f"  logical volume [{lab}]: median {np.median(lv):.3f} (n={len(lv)})")

qs = [min(p * t for p, t in pooled[c]) / min(p * t for p, t in rh_fronts[c])
      for c in pooled if pooled[c] and c in rh_fronts]
print(f"  qubit-seconds: median {np.median(qs):.3f} (n={len(qs)})")

# ---- bound gap (verify2 convention: min space-time point vs floor) ----
from plot_paper_pareto import floor_front  # noqa: E402


def gmean(v):
    return math.exp(sum(math.log(x) for x in v) / len(v))


bound = {}
for c in invs:
    fl = floor_front(invs[c], False)
    if fl:
        bound[c] = min(fl, key=lambda pt: pt[0] * pt[1])


def gap(front_map):
    best = {c: min(f, key=lambda pt: pt[0] * pt[1])
            for c, f in front_map.items() if f}
    cs = [c for c in best if c in bound]
    gs = gmean([best[c][0] / bound[c][0] for c in cs])
    gt = gmean([best[c][1] / bound[c][1] for c in cs])
    return gs * gt, len(cs)


g_pm, n_pm = gap(pooled)
g_rh, n_rh = gap(rh_fronts)
print(f"  bound gap: PM {g_pm:.3f} (n={n_pm}) vs RushHour {g_rh:.3f} "
      f"(n={n_rh}); ratio {g_pm / g_rh:.3f}")
