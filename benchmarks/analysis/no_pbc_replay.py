"""PureMagic model-boundary decomposition: the no-PBC replay and the
floor-ratio table behind the evaluation's two boundary numbers.

(1) Floor ratio. PureMagic's omega=1 PPM-transpiled program depth
    (ppm_depth in data/puremagic.csv) divided by the circuit's
    merge-weighted dependency floor (l_merge in data/invariants.csv
    -- the same floor rushhour.csv's `overhead` column divides by:
    timespan/overhead == l_merge on every sweep row). Clifford absorption
    compresses the reaction-relevant dependency chain to T-to-T only, so
    the transpiled program is depth-wise below the circuit-model floor:
    median 0.64x, on 35/35 circuits. The omega=inf arm is reported for
    contrast (deeper than the floor wherever high-weight products
    serialize; below it on 13/35).

(2) No-PBC replay. PureMagic's scheduler replayed on identity-frame
    programs -- the same Clifford+T circuits mapped one PPM item per gate
    with no Clifford absorption: t/tdg -> Z<T>, cx -> Z.X<CX>,
    s/sdg -> Z<S>, h -> the S,SX,S burst (paulis Z,X,Z), x/z/reset
    dropped (Pauli frame), terminal Z<M> per qubit. The artifact
    scheduler ran these programs over the shipped pricing grid
    (35 circuits x cultivation occupancy {2,3,5,9,17,43} x seeds
    {29,30,31}) and each schedule was replayed under the reaction-exact
    critical-path semantics of puremagic-replay/semantics.md; the
    per-seed runs and per-(circuit,cult,d) medians are committed as
    puremagic-replay/replay_noabs.csv and replay_med_noabs.csv
    (schema of replay.csv / replay_med.csv, omega column = "na").
    This script prices those medians through the shipped puremagic_front
    conventions (occupancy stretch + reaction blocks, cultivation classes
    matched to distance) and compares the resulting per-circuit Pareto
    fronts against RushHour's shipped fronts with the matched-T_succ
    convention of plot_paper_eval.matched_ratio: RushHour wins 35/35 at a
    median 6.1x, and the no-PBC arm's bound gap (qubit-seconds vs the
    circuit-model floor front) is ~34x versus RushHour's ~4.9x.

Writes data/rushhour_no_pbc.csv (per-circuit matched ratio and floor
ratios) and prints the summary numbers.

Run from benchmarks/: ../.venv/bin/python analysis/no_pbc_replay.py
"""
import argparse
import csv
import math
import os
import statistics
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "plot"))
os.chdir(BASE)

import plot_paper_pareto as pp  # noqa: E402
import plot_paper_eval as pe  # noqa: E402
from plot_paper_pareto import (T_CYC, T_REACT, FEAS, p_cyc, p_mag,  # noqa: E402
                               phys_near_square, pareto, occ_rounds,
                               floor_front)

NOABS_MED = os.path.join(BASE, "puremagic-replay", "replay_med_noabs.csv")
OUT = os.path.join(BASE, "data", "rushhour_no_pbc.csv")


def noabs_fronts():
    """circuit -> Pareto front of (phys, T_succ) for the no-PBC replay,
    priced exactly like the shipped PureMagic rows (reaction blocks
    folded into occupancy, cultivation class matched to distance)."""
    pts = {}
    for r in csv.DictReader(open(NOABS_MED)):
        d = int(r["d"])
        assert occ_rounds(d) == int(r["cult"])
        t_r = T_REACT / (d * T_CYC)
        m = float(r["t_gates"])
        s_cliff = float(r["occ_stretch_med"]) + m * t_r
        p = math.exp(-(p_cyc(d) * d * s_cliff + p_mag(d) * m))
        if p <= FEAS:
            continue
        pts.setdefault(r["circuit"], []).append(
            (phys_near_square(int(r["tiles"]), d),
             T_CYC * d * float(r["lp_med"]) / p))
    return {c: pareto(v) for c, v in pts.items()}


def gmean(v):
    return math.exp(sum(math.log(x) for x in v) / len(v))


def bound_gap(front_map, invs):
    """Geomean space-gap x geomean time-gap of each front's best
    qubit-seconds point against the circuit-model floor front."""
    bound = {}
    for c in invs:
        fl = floor_front(invs[c], False)
        if fl:
            bound[c] = min(fl, key=lambda pt: pt[0] * pt[1])
    best = {c: min(f, key=lambda pt: pt[0] * pt[1])
            for c, f in front_map.items() if f}
    cs = sorted(set(best) & set(bound))
    gs = gmean([best[c][0] / bound[c][0] for c in cs])
    gt = gmean([best[c][1] / bound[c][1] for c in cs])
    return gs * gt, len(cs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=OUT, help="output CSV (default: %(default)s)")
    out = ap.parse_args().out
    invs, rh_fronts = pp.load()
    na = noabs_fronts()

    l_merge = {c: invs[c][3] for c in invs}
    ppm = {}
    for arm, key in (("w1", "1"), ("winf", "inf")):
        for r in pp.rows("puremagic", arm):
            if r["omega"] == key:
                ppm.setdefault(key, {})[r["circuit"]] = float(r["ppm_depth"])

    rows = []
    for c in sorted(rh_fronts):
        rows.append({
            "circuit": c,
            "matched_tsucc_ratio": pe.matched_ratio(na[c], rh_fronts[c]),
            "ppm_depth_w1": ppm["1"][c],
            "ppm_depth_winf": ppm["inf"][c],
            "l_merge": l_merge[c],
            "floor_ratio_w1": ppm["1"][c] / l_merge[c],
            "floor_ratio_winf": ppm["inf"][c] / l_merge[c],
        })
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()),
                           lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    mr = [r["matched_tsucc_ratio"] for r in rows]
    wins = sum(1 for x in mr if x > 1.0)
    print(f"no-PBC replay vs RushHour (matched T_succ): median "
          f"{np.median(mr):.2f}x, RushHour ahead on {wins}/{len(mr)}")

    for w_, lab in (("1", "w=1"), ("inf", "w=inf")):
        fr = [r[f"floor_ratio_w{'1' if w_ == '1' else 'inf'}"] for r in rows]
        below = sum(1 for x in fr if x < 1.0)
        print(f"{lab} ppm_depth / l_merge floor: median "
              f"{statistics.median(fr):.2f}, below floor on "
              f"{below}/{len(fr)}")

    for lab, fm in (("no-PBC", na), ("RushHour", rh_fronts)):
        g, n = bound_gap(fm, invs)
        print(f"bound gap {lab}: {g:.2f}x (n={n})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
