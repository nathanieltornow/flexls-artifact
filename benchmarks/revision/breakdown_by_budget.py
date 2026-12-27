"""Matched-qubit speedup per design, split by chip size relative to each
circuit's physical minimum (floor_front's first point). Reuses breakdown_all."""
import sys, io, contextlib, math, numpy as np
sys.argv = [sys.argv[0]]
with contextlib.redirect_stdout(io.StringIO()):
    import breakdown_all as B
import plot_paper_pareto as P
_invs, _ = P.load()
bmin = {c: P.floor_front(_invs[c], False)[0][0] for c in _invs}
bins = [(0, 1.5), (1.5, 2), (2, 3), (3, 5), (5, 1e9)]
print("design     " + "  ".join(f"{lo:g}-{hi:g}x".rjust(12) for lo, hi in bins))
for name, fn in B.systems.items():
    cells = []
    for lo, hi in bins:
        v, circ = [], set()
        for c in B.inv:
            for b in fn(c):
                k = b["phys"]/bmin[c]
                if not (lo < k <= hi): continue
                cov = [f for f in B.fl.get(c, []) if f["phys"] <= b["phys"]]
                if not cov: continue
                f = min(cov, key=lambda f: f["ts"]); v.append(b["ts"]/f["ts"]); circ.add(c)
        cells.append(f"{np.median(v):5.2f} n={len(v):3d}/{len(circ):2d}" if v else "      -     ")
    print(f"{name:10s} " + "  ".join(cells))

print("\nmedian smallest chip / physical minimum, per circuit")
for name, fn in B.systems.items():
    v = [min(b["phys"] for b in fn(c))/bmin[c] for c in B.inv if fn(c)]
    print(f"{name:10s} {np.median(v):.2f}  (min {min(v):.2f}, n={len(v)})")
v = [min(f["phys"] for f in B.fl[c])/bmin[c] for c in B.inv if B.fl.get(c)]
print(f"{'FlexLS':10s} {np.median(v):.2f}  (min {min(v):.2f}, n={len(v)})")
