"""Family speedup strip: one tight row of shared-y panels, linear y
clipped at 9x. Gray: no system runs; cyan: only RushHour (speedup
unbounded); curve: median speedup over the best feasible baseline."""
import sys, math
sys.path.insert(0, "benchmarks/plot")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter
from paper_plotting import figsize, save, setup, disp
setup(latex=False)
from plot_paper_pareto import load, floor_front, THEME
from plot_paper_eval import baseline_fronts, GAP_FAMILY_LABELS

invs, rh_fronts = load()
base = baseline_fronts(invs)
names = ("TACO", "DASCOT", "Litinski", "O3LS", "LSQCA", "PureMagic", "liblsqecc")
bound_min = {c: floor_front(invs[c], False)[0][0] for c in invs}
BLUE = THEME["RushHour"]["color"]
NAVY = "#08306B"

def best_at(front, budget):
    v = [t for p, t in front if p <= budget]
    return min(v) if v else None

fams = sorted({c.rsplit("_n", 1)[0] for c in invs})
ks = np.geomspace(1.0, 5.0, 80)

def draw(log, fname):
    TOP = 60.0 if log else 9.0
    plt.rcParams["figure.constrained_layout.use"] = False
    fig, axes = plt.subplots(1, len(fams), sharey=True,
                             figsize=figsize("double-column", scale_h=0.58),
                             gridspec_kw={"wspace": 0.32})
    fig.subplots_adjust(left=0.082, right=0.992, top=0.86, bottom=0.30)
    for ax, f in zip(axes, fams):
        members = [c for c in invs if c.rsplit("_n", 1)[0] == f]
        med = []
        for k in ks:
            rs = []
            for c in members:
                budget = k * bound_min[c]
                rh_v = best_at(rh_fronts.get(c, []), budget)
                if rh_v is None:
                    continue
                bv = [best_at(base[n][c], budget) for n in names
                      if c in base.get(n, {})]
                bv = [x for x in bv if x is not None]
                rs.append(min(bv) / rh_v if bv else np.inf)
            r = np.sort(rs)
            med.append(r[max(0, int(math.ceil(0.5 * len(r))) - 1)]
                       if len(r) else np.inf)
        med = np.array(med)
        fin = np.isfinite(med)
        x0 = ks[fin][0] if fin.any() else 5.0
        rh_entries = [min(p for p, _ in rh_fronts[c]) / bound_min[c]
                      for c in members if rh_fronts.get(c)]
        x_rh = min(max(float(np.median(rh_entries)) if rh_entries else 1.0,
                       1.0), x0)
        ax.axvspan(1.0, x_rh, color="#E4E4E4", lw=0, zorder=0)
        ax.axvspan(x_rh, x0, color="#00C8FF", alpha=0.38, lw=0, zorder=0)
        if fin.any():
            ax.plot([x0, x0], [min(med[fin][0], TOP), TOP], color=BLUE,
                    lw=1.4, zorder=4)
            ax.plot([x0], [TOP * (0.73 if log else 0.94)], marker="^",
                    color=BLUE, ms=3.2, zorder=5)
            ax.plot(ks[fin], med[fin], color=BLUE, lw=1.4, zorder=4)
        ax.axhline(1.0, color="gray", ls=":", lw=0.7, zorder=1)
        ax.set_xscale("log")
        if log:
            ax.set_yscale("log")
            ax.set_ylim(0.4, TOP)
        else:
            ax.set_ylim(0.0, TOP)
        ax.set_xlim(1.0, 5.0)
        ax.set_xticks([1, 5])
        ax.set_xticklabels(["$1$", "$5\\times$"], fontsize=5.5)
        tl = ax.get_xticklabels()
        tl[0].set_ha("left")
        tl[1].set_ha("right")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(GAP_FAMILY_LABELS.get(f, f), fontsize=6.2, pad=2)
    if log:
        axes[0].set_yticks([1, 3, 10, 30])
        axes[0].set_yticklabels(
            ["$1\\times$", "$3\\times$", "$10\\times$", "$30\\times$"],
            fontsize=6)
    else:
        axes[0].set_yticks([0, 1, 3, 6, 9])
        axes[0].set_yticklabels(
            ["$0$", "$1\\times$", "$3\\times$", "$6\\times$", "$9\\times$"],
            fontsize=6)
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel("Speedup over best\nfeasible baseline", fontsize=6.5)
    fig.supxlabel("Chip size / physical minimum per benchmark",
                  fontsize=7.5, x=0.76, y=0.045)
    fig.legend(handles=[
        Patch(facecolor="#E4E4E4", edgecolor="black", linewidth=0.8,
              label="no system"),
        Patch(facecolor="#00C8FF", alpha=0.38, edgecolor="black",
              linewidth=0.8, label=f"only {disp('RushHour')}")],
        frameon=False, fontsize=6.5, ncol=2, loc="lower left",
        bbox_to_anchor=(0.07, -0.045))
    save(fig, fname)
    plt.rcParams["figure.constrained_layout.use"] = True

draw(False, "family-regimes")
print("done")
