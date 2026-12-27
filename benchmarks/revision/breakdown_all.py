"""Matched-qubit T_succ factorization (distance x rounds x retries) for every
baseline, pooled over each baseline's frontier points against FlexLS's fastest
point on no more physical qubits. Mirrors plot_paper_pareto's front pricing."""
import math, numpy as np
from collections import defaultdict
import plot_paper_pareto as P
from plot_paper_pareto import (DS, FEAS, T_CYC, T_REACT, p_cyc, p_mag, v_cult, occ_rounds,
                               phys_near_square, rows, _DMEAS, PM_PROFILED_T_REACT)

def pareto(recs):
    best, out = float("inf"), []
    for r in sorted(recs, key=lambda r: (r["phys"], r["ts"])):
        if r["ts"] < best: best = r["ts"]; out.append(r)
    return out

def rec(phys, d, l, p): return dict(phys=phys, ts=T_CYC*d*l/p, d=d, L=l, p=p)

def lit(c):
    pts = []
    for r in rows("litinski"):
        if r["circuit"] != c: continue
        tiles, steps, m = float(r["tiles"]), float(r["time_steps"]), float(r["n_t"])
        dt = (2.0 if r["architecture"] == "fast" else 1.0) * float(r["n"])
        for d in DS:
            tr = T_REACT/(d*T_CYC); l = steps + tr*m
            p = math.exp(-(p_cyc(d)*d*(tiles*steps + dt*tr*m) + p_mag(d)*m))
            if p > FEAS: pts.append(rec(phys_near_square(math.ceil(tiles + v_cult(d)*m/l), d), d, l, p))
    return pareto(pts)

def taco(c, g):
    pts = []
    for (d, k, _), (sched, m, dep, q, busy, fac) in g.get(c, {}).items():
        if (m and d < 5) or fac < 0: continue
        l = sched/d
        p = math.exp(-(p_cyc(d)*d*(q*l + busy/d + m*T_REACT/(d*T_CYC)) + p_mag(d)*m))
        if p > FEAS: pts.append(rec(phys_near_square(math.ceil(1.5*q + 4*k + fac), d), d, l, p))
    return pareto(pts)

def lsqca(c, g):
    pts = []
    for tiles, steps, m in g.get(c, []):
        for d in DS:
            tr = T_REACT/(d*T_CYC); l = steps + tr*m
            p = math.exp(-(p_cyc(d)*d*tiles*l + p_mag(d)*m))
            if p > FEAS: pts.append(rec(phys_near_square(math.ceil(tiles + v_cult(d)*m/l), d), d, l, p))
    return pareto(pts)

def o3ls(c, g):
    pts = []
    for tiles, steps, m, occ, q in g.get(c, []):
        for d in DS:
            tr = T_REACT/(d*T_CYC); l = steps + tr*_DMEAS.get(c, m)
            p = math.exp(-(p_cyc(d)*d*(occ + q*(l - steps)) + p_mag(d)*m))
            if p > FEAS: pts.append(rec(phys_near_square(math.ceil(tiles + v_cult(d)*m/l), d), d, l, p))
    return pareto(pts)

def lib(c, g):
    pts = []
    for tiles, steps, m, occ, q in g.get(c, []):
        for d in DS:
            tr = T_REACT/(d*T_CYC); l = steps + tr*m
            p = math.exp(-(p_cyc(d)*d*(occ + q*(l - steps)) + p_mag(d)*m))
            if p > FEAS: pts.append(rec(phys_near_square(tiles, d), d, l, p))
    return pareto(pts)

def pm(c, g):
    pts = []
    for (tiles, steps, m, md, occ, dc, cult, raw, occ_raw) in g.get(c, []):
        for d in DS:
            if cult != occ_rounds(d): continue
            tr = T_REACT/(d*T_CYC)
            l = max(raw + max(steps - raw, 0.0)*(T_REACT/PM_PROFILED_T_REACT), tr*md)
            p = math.exp(-(p_cyc(d)*d*(occ_raw + dc*(l - raw)) + p_mag(d)*m))
            if p > FEAS: pts.append(rec(phys_near_square(tiles, d), d, l, p))
    return pareto(pts)

import os
ONLY_ZERO_RESHAPE = bool(os.environ.get("ONLY_ZERO_RESHAPE"))
inv = {r["circuit"]: r for r in rows("invariants")}
fl = defaultdict(list)
for r in rows("rushhour", "base"):
    if float(r["p_success"]) <= FEAS: continue
    fl[r["circuit"]].append(dict(phys=int(r["phys"]), ts=float(r["t_success_s"]), d=int(r["d"]),
                                 L=float(r["timesteps"]), p=float(r["p_success"]),
                                 resh=int(r["n_reconfigure"])))
tg, lg, og, bg, pg = P.load_taco(), P.load_lsqca(), P.load_o3ls(), P.load_liblsqecc(), P.load_puremagic()
systems = {"liblsqecc": lambda c: lib(c, bg), "LSQCA": lambda c: lsqca(c, lg), "O3LS": lambda c: o3ls(c, og),
           "Litinski": lit, "TACO": lambda c: taco(c, tg), "PureMagic": lambda c: pm(c, pg)}
# sanity: our fronts reproduce the paper's fronts
import plot_paper_eval as E
ref = E.baseline_fronts({c: None for c in inv})
for name, fn in systems.items():
    v = []
    for c in inv:
        mine = [(x["phys"], x["ts"]) for x in fn(c)]
        paper = ref.get(name, {}).get(c, [])
        v.append(len(mine) == len(paper) and all(
            p == q and math.isclose(s, t, rel_tol=1e-9)
            for (p, s), (q, t) in zip(mine, paper)))
    tot = []
    for c in inv:
        floor = float(inv[c]["l_merge"])
        for b in fn(c):
            cov = [f for f in fl.get(c, []) if f["phys"] <= b["phys"]]
            if not cov: continue
            f = min(cov, key=lambda f: f["ts"])
            if ONLY_ZERO_RESHAPE and f["resh"] > 0: continue
            tot.append((b["ts"]/f["ts"], b["d"]/f["d"], b["L"]/f["L"], f["p"]/b["p"], b["L"]/floor, f["L"]/floor))
    if not tot:
        print(f"{name:9s} no matched pairs"); continue
    a = np.array(tot); med = np.median(a, axis=0)
    print(f"{name:9s} fronts match paper {sum(v)}/{len(v)}  n={len(a):3d}  total {med[0]:5.2f} = d {med[1]:4.2f} x L {med[2]:5.2f} x retries {med[3]:4.2f}  | design L/floor {med[4]:5.2f}  FlexLS L/floor {med[5]:4.2f}")
