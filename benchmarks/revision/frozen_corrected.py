"""Frozen-ablation numbers as published and with unattempted layouts restored.

The frozen sweep's adaptive round 2 never runs for a circuit whose frozen
round-1 frontier is too short, so its larger rectangles are never compiled.
A rectangle whose dynamic compile issues no reshape compiles identically
when frozen (the switch acts only inside reshape_step), so it is counted as
surviving in the corrected version."""
import numpy as np
from collections import defaultdict
import plot_paper_pareto as P, plot_paper_eval as E
invs, _ = P.load()
frozen_ok = defaultdict(set)
for r in E.load_rows("rushhour", "static"):
    frozen_ok[r["circuit"]].add(r["selector"])
zero = defaultdict(set)
for r in E.load_rows("rushhour", "base"):
    if int(r["n_reconfigure"]) == 0:
        zero[r["circuit"]].add(r["selector"])
# sanity: a selector the frozen sweep compiled should have a reshape-free dynamic row
bad = sum(1 for c in frozen_ok for s in frozen_ok[c] if s not in zero[c])
print("frozen-compiled selectors without a reshape-free dynamic row:", bad)
for label, rule in [("published", lambda c, s: s in frozen_ok[c]),
                    ("corrected", lambda c, s: s in frozen_ok[c] or s in zero[c])]:
    seen, per = set(), defaultdict(lambda: [0, 0]); hx, alive = [], []
    restored = defaultdict(int)
    for r in E.load_rows("rushhour", "base"):
        k = (r["circuit"], r["selector"])
        if k in seen or r["circuit"] not in invs: continue
        seen.add(k)
        ok = rule(*k)
        if ok and k[1] not in frozen_ok[k[0]]: restored[k[0]] += 1
        per[k[0]][0] += 1; per[k[0]][1] += 0 if ok else 1
        hx.append(E.headroom(r, invs)); alive.append(ok)
    rem = {c: v[1] / v[0] for c, v in per.items()}
    hx, alive = np.array(hx), np.array(alive, float)
    bins = [(0, 1.5), (1.5, 3), (3, 5), (5, 1e9)]
    print(f"\n{label}: median removed {100*np.median(list(rem.values())):.1f}%, max {100*max(rem.values()):.1f}% ({max(rem, key=rem.get)})")
    print("  survival per bin:", [f"{100*alive[(hx>=a)&(hx<b)].mean():.0f}% of {int(((hx>=a)&(hx<b)).sum())}" for a, b in bins])
    if restored: print("  restored selectors per circuit:", dict(restored))
    top = sorted(rem.items(), key=lambda x: -x[1])[:3]
    print("  three largest removals:", [(c, f"{100*v:.0f}%") for c, v in top])
