"""Compare FlexLS with and without on-demand use of spare tiles.

Usage (from benchmarks/plot):
    PYTHONPATH=.:../revision uv run --frozen --group bench python \
        ../revision/corridor_ablation.py <base.csv> <corridor_only.csv>

Both CSVs are rushhour_sweep outputs from the same code, and a combined
file such as benchmarks/data/rushhour.csv contributes its `base` arm; the second was run
with RUSHHOUR_CORRIDOR_ONLY=1. The script reports, per headroom bin (selector
tiles per logical qubit), the median slowdown of the corridor-only arm at a
matched physical-qubit budget, and the median matched-qubit lead of each arm
over Litinski and TACO.
"""
import csv
import io
import sys
import contextlib
from collections import defaultdict

import numpy as np

sys_argv = sys.argv[1:]
sys.argv = sys.argv[:1]
with contextlib.redirect_stdout(io.StringIO()):
    import breakdown_all as B
from plot_paper_pareto import FEAS


def load(path):
    """Return {circuit: [point]} for feasible operating points of one sweep."""
    out = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r.get("arm", "base") != "base" or float(r["p_success"]) <= FEAS:
            continue
        n, m = (int(x) for x in r["selector"].split(":")[0].split("x"))
        out[r["circuit"]].append(dict(
            phys=int(r["phys"]), ts=float(r["t_success_s"]),
            tpq=n * m / int(r["circuit_qubits"]), resh=int(r["n_reconfigure"]),
            L=float(r["timesteps"])))
    return out


def best_within(points, phys):
    """Return the fastest point using at most `phys` physical qubits, or None."""
    cov = [p for p in points if p["phys"] <= phys]
    return min(cov, key=lambda p: p["ts"]) if cov else None


BINS = [(0, 1.5), (1.5, 3), (3, 5), (5, 1e9)]


def bin_of(tpq):
    return next(b for b in BINS if b[0] <= tpq < b[1])


base, corr = load(sys_argv[0]), load(sys_argv[1])

print("corridor-only slowdown at matched qubits, at each base point")
slow, lost, resh = defaultdict(list), defaultdict(int), defaultdict(list)
for c, pts in base.items():
    for p in pts:
        # Compare each arm's fastest point within this budget, so a
        # non-frontier base point is not compared against a faster one.
        p = best_within(pts, p["phys"])
        b = bin_of(p["tpq"])
        q = best_within(corr.get(c, []), p["phys"])
        if q is None:
            lost[b] += 1
            continue
        slow[b].append(q["ts"] / p["ts"])
        resh[b].append(q["resh"])
for b in BINS:
    v = slow[b]
    if v or lost[b]:
        print(f"  {b[0]:g}-{b[1]:g} tiles/qubit: median {np.median(v) if v else float('nan'):.2f}x "
              f"(n={len(v)}, no corridor-only point fits: {lost[b]}), "
              f"median reshapes of the corridor-only point {np.median(resh[b]) if resh[b] else 0:.0f}")

print("\nminimum chip, corridor-only / base, per circuit")
r = [min(p["phys"] for p in corr[c]) / min(p["phys"] for p in base[c])
     for c in base if corr.get(c)]
print(f"  median {np.median(r):.2f}, max {max(r):.2f}, circuits infeasible: "
      f"{sum(1 for c in base if not corr.get(c))}")

for name in ("Litinski", "TACO", "O3LS", "LSQCA", "liblsqecc", "PureMagic"):
    fn = B.systems[name]
    rows = defaultdict(lambda: defaultdict(list))
    for c in B.inv:
        for bp in fn(c):
            fb = best_within(base.get(c, []), bp["phys"])
            if fb is None:
                continue
            key = "no reshape" if fb["resh"] == 0 else "reshapes"
            fc = best_within(corr.get(c, []), bp["phys"])
            rows[key]["base"].append(bp["ts"] / fb["ts"])
            rows[key]["corr"].append(bp["ts"] / fc["ts"] if fc else 0.0)
    for key in ("no reshape", "reshapes"):
        d = rows[key]
        if d["base"]:
            print(f"{name:9s} where base FlexLS {key:10s}: n={len(d['base']):3d}  "
                  f"lead base {np.median(d['base']):5.2f}x  corridor-only {np.median(d['corr']):5.2f}x")
