"""Per-omega-arm PureMagic vs RushHour matched-T_succ medians, for the
shipped reimplementation rows and the real-artifact rows. Filters rows by
the omega column across every arm of puremagic.csv."""
import csv
import os
import sys

import numpy as np

from pathlib import Path as _P
_R = _P(__file__).resolve().parent
sys.path.insert(0, str(_R.parents[1] / "benchmarks" / "plot"))
import plot_paper_pareto as pp  # noqa: E402
import plot_paper_eval as pe  # noqa: E402

SHIPPED = str(_R.parents[1] / "benchmarks" / "data")
SHADOW = str(_R / "shadow_data")
ADDERS = ("cdkm", "modadd")


def load_pm_filtered(data_dir, omega):
    geom, seen_omegas = {}, set()
    for r in pp.rows("puremagic", data_dir=data_dir):
        if r["mode"] != "puremagic":
            continue
        seen_omegas.add(r["omega"])
        if omega is not None and r["omega"] != omega:
            continue
        geom.setdefault(r["circuit"], []).append((
            int(r["n_patches"]), float(r["timesteps"]),
            float(r["t_gates"]), float(r["meas_depth"]),
            float(r["occupied_blocks"]), float(r["n_data_cells"]),
            float(r["cultivation_cycles"]),
        ))
    return geom, seen_omegas


def run(data_dir, label):
    pp.DATA = data_dir
    invs, rh_fronts = pp.load()
    print(f"\n=== {label} ===")
    for arm in ("1", "inf", None):
        geom, seen = load_pm_filtered(data_dir, arm)
        ratios, adder_r, wins = {}, {}, []
        for c in sorted(invs):
            front = pp.puremagic_front(c, geom)
            if not front:
                continue
            r = pe.matched_ratio(front, rh_fronts[c])
            if r is None:
                continue
            ratios[c] = r
            if r < 1:
                wins.append(c)
            if any(c.startswith(a) for a in ADDERS):
                adder_r[c] = r
        vals = np.array(list(ratios.values()))
        name = f"omega={arm}" if arm else f"pooled({','.join(sorted(seen))})"
        print(f"  {name}: n={len(vals)} median {np.median(vals):.2f}x "
              f"geomean {np.exp(np.mean(np.log(vals))):.2f}x  "
              f"PM-ahead on {len(wins)}/{len(vals)}")
        if adder_r:
            av = np.array(list(adder_r.values()))
            print(f"    adders (n={len(av)}): median {np.median(av):.2f}x  "
                  + " ".join(f"{c}:{v:.2f}"
                             for c, v in sorted(adder_r.items())))


run(SHIPPED, "SHIPPED reimplementation rows")
run(SHADOW, "REAL ARTIFACT rows (shadow)")
