"""Introduction figure: the field as median frontier curves.

One panel: per design, the suite-median best time over the FLASQ
bound at each chip budget (infeasible circuits counted as infinite),
truncated at the design's median last swept operating point, so a
curve's extent is its span. Gray: no system runs; cyan: only
RushHour. Litinski is a resource-estimate model, not a compiler.
"""

import math
import sys

sys.path.insert(0, "benchmarks/plot")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from paper_plotting import figsize, save, setup, disp

setup(latex=False)

import plot_paper_pareto as pp
from plot_paper_pareto import THEME

BLUE = THEME["RushHour"]["color"]
GRAY_REGION = "0.92"

# ── data ─────────────────────────────────────────────────────────────────

invs, rh = pp.load()
o3 = pp.load_o3ls()
lq = pp.load_lsqca()
pm = pp.load_puremagic()
ll = pp.load_liblsqecc()
tc = pp.load_taco()

DESIGNS = {
    "LSQCA": lambda c: pp.lsqca_front(c, lq),
    "TACO": lambda c: pp.taco_front(c, tc),
    "Litinski": lambda c: pp.litinski_front(c),
    "liblsqecc": lambda c: pp.liblsqecc_front(c, ll),
    "O3LS": lambda c: pp.o3ls_front(c, o3),
    "PureMagic": lambda c: pp.puremagic_front(c, pm),
}


def norm(front, floor):
    """Per-circuit normalization: chip size by the bound's smallest feasible
    chip, time by the bound's time at matched size (log-log interpolation)."""
    fx = np.log([p for p, _ in floor])
    fy = np.log([t for _, t in floor])
    x0 = floor[0][0]
    return [(p / x0, t / math.exp(np.interp(math.log(p), fx, fy)))
            for p, t in front]


circs = [c for c in invs if c in rh]
floors = {c: pp.floor_front(invs[c], False) for c in circs}
menu = {c: {n: norm(f, floors[c]) for n, g in DESIGNS.items() if (f := g(c))}
        for c in circs}
rhn = {c: norm(rh[c], floors[c]) for c in circs}


def best_at(pts, budget):
    v = [y for x, y in pts if x <= budget]
    return min(v) if v else float("inf")


XS = np.linspace(1.0, 5.0, 1200)
# Suite-median best-of-any-design curve: not drawn, but its first finite
# budget is where some published design fits at all -- the right edge of
# the gray infeasible region.
black = np.array([
    np.median([min(best_at(p, x) for p in menu[c].values()) for c in circs])
    for x in XS])
blue = np.array([
    np.median([best_at(rhn[c], x) for c in circs]) for x in XS])
black[~np.isfinite(black)] = np.nan
blue[~np.isfinite(blue)] = np.nan

# dot x: the design's best-product operating chip -- per circuit, the x of
# its least-(x*y) frontier point, median over circuits; y = the design's
# own median time at that budget, over ALL circuits with infeasible
# counted as infinity -- the same conditioning as the best-of-designs
# curve, so every dot lies on or above it by construction. Whiskers on
# both axes: bootstrap CI95 of the respective median; jackknife
# (drop-one-circuit) ranges printed for the ledger.
import random as _random
_random.seed(7)

def _boot_ci(v, n_boot=2000):
    meds = sorted(float(np.median(_random.choices(v, k=len(v))))
                  for _ in range(n_boot))
    return meds[50], meds[1949]

def _best_product_x(front):
    return min(front, key=lambda pt: pt[0] * pt[1])[0]

chosen_of = {
    n: [_best_product_x(menu[c][n]) for c in circs if n in menu[c]]
    for n in DESIGNS
}
dot_x = {n: float(np.median(v)) for n, v in chosen_of.items()}
x_ci = {n: _boot_ci(v) for n, v in chosen_of.items()}
def _padded(n):
    return [best_at(menu[c].get(n, []), dot_x[n]) for c in circs]
own_time = {n: float(np.median(_padded(n))) for n in DESIGNS}
own_ci = {}
for n in DESIGNS:
    v = _padded(n)
    own_ci[n] = _boot_ci(v)
    jk = [float(np.median(v[:i] + v[i+1:])) for i in range(len(v))]
    jk_f = [x for x in jk if np.isfinite(x)]
    print(f"JACKKNIFE {n}: median {own_time[n]:.1f} "
          f"drop-one range [{min(jk_f):.1f}, {max(jk_f):.1f}]"
          f"{' (some inf)' if len(jk_f) < len(jk) else ''}")
for n in DESIGNS:
    print(f"MARKER {n}: x {dot_x[n]:.2f} [{x_ci[n][0]:.2f}, {x_ci[n][1]:.2f}] "
          f"y {own_time[n]:.1f} [{own_ci[n][0]:.1f}, {own_ci[n][1]:.1f}]")

black_start = XS[np.isfinite(black)][0]
blue_start = XS[np.isfinite(blue)][0]

# ── figure ───────────────────────────────────────────────────────────────

fig = plt.figure(figsize=figsize("single-column", scale_h=0.82))
ax_b = fig.subplots(1, 1)
ax_a = None  # serialization panel retired: the floor discussion lives in
# the evaluation's model-boundary question, where its normalization can be
# scoped per program representation

# (b) best achievable time vs chip budget
ax_b.axvspan(1.0, blue_start, color=GRAY_REGION, zorder=0, lw=0)
ax_b.axvspan(blue_start, black_start, color="#00C8FF", alpha=0.30,
             zorder=0, lw=0)
ax_b.text(math.sqrt(1.0 * blue_start), 13.0, "no system",
          fontsize=6.2, color="0.45", ha="center", va="center",
          rotation=90)
ax_b.text(math.sqrt(blue_start * black_start), 30.0, f"only {disp('RushHour')}",
          fontsize=6.2, color=BLUE, ha="center", va="center",
          rotation=90)
ax_b.axhline(1.0, color="0.6", linestyle=":", linewidth=0.8, zorder=1)
ax_b.text(4.42, 1.09, "FLASQ bound", fontsize=6.5, color="0.45",
          ha="right", va="bottom")
# field only: each design as its suite-median frontier curve under one
# shared convention (best achievable at each budget, infeasible circuits
# counted as infinite), labeled at its right end
label_at = {}
def _median_end(fronts_by_circ):
    ends = [max(x for x, _ in pts) for pts in fronts_by_circ if pts]
    return float(np.median(ends))
for _n in DESIGNS:
    _med = np.array([
        np.median([best_at(menu[c].get(_n, []), x) for c in circs])
        for x in XS])
    _med[~np.isfinite(_med)] = np.nan
    _x_end = _median_end([menu[c].get(_n, []) for c in circs])
    _med[XS > _x_end] = np.nan
    _stc = THEME[_n]
    ax_b.plot(XS, _med, color=_stc["color"], linewidth=1.4,
              linestyle=_stc["linestyle"], zorder=3)
    _fin = np.isfinite(_med) & (XS <= 4.5)
    if _fin.any():
        label_at[_n] = (XS[_fin][-1], _med[_fin][-1])
# RushHour: same convention, same truncation rule
_rh_med = np.array([np.median([best_at(rhn[c], x) for c in circs])
                    for x in XS])
_rh_med[~np.isfinite(_rh_med)] = np.nan
_rh_end = _median_end([rhn[c] for c in circs])
_rh_med[XS > _rh_end] = np.nan
ax_b.plot(XS, _rh_med, color=BLUE, linewidth=1.9, zorder=5)
_offs = {"LSQCA": (-14, -5), "O3LS": (-2, -4),
         "TACO": (-2, 3), "Litinski": (14, 5), "PureMagic": (-2, 7)}
_ll = np.isfinite if False else None
for _n in ("liblsqecc",):
    _medv = np.array([
        np.median([best_at(menu[c].get(_n, []), x) for c in circs])
        for x in XS])
    _vis = np.isfinite(_medv) & (_medv <= 55.0)
    if _vis.any():
        label_at[_n] = (XS[_vis][0], _medv[_vis][0])
_offs["liblsqecc"] = (12, 4)
for _n, (_x, _y) in label_at.items():
    _lbl = _n + "$^*$" if _n == "Litinski" else _n
    ax_b.annotate(_lbl, (_x, _y), textcoords="offset points",
                  xytext=_offs.get(_n, (0, 6)), fontsize=6.6, ha="right",
                  color=THEME[_n]["color"], zorder=6)
ax_b.text(4.42, 82, "$^*$resource model", fontsize=6.0,
          color="0.45", ha="right", va="top")
ax_b.annotate(f"{disp('RushHour')},\none architecture", (2.05, 1.75),
              fontsize=7, color=BLUE, ha="center")
ax_b.set_yscale("log")
ax_b.set_xticks([1, 2, 3, 4])
ax_b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}\\times$"))
ax_b.set_xlim(1.0, 4.5)
ax_b.set_ylim(0.93, 100)
ax_b.yaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100]))
ax_b.yaxis.set_minor_locator(NullLocator())
ax_b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}\\times$"))
ax_b.set_xlabel("Chip size over bound", labelpad=1)
ax_b.set_ylabel("Time over bound", labelpad=1)


save(fig, "intro-limitations")
