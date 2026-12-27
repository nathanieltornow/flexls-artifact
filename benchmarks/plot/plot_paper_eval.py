"""Motivation and evaluation figures beyond the Pareto panels.

Companion to ``plot_paper_pareto.py``, importing its pricing pipeline, data
loaders, and THEME so every system renders identically across all figures.
Reads the per-system CSVs in ``benchmarks/data/`` and writes to ``figures/``.

Figures:
  menu             combined motivation figure: (a) suite-wide qubit-seconds
                   bill, (b) one circuit's plane, (c) menu penalty divergence
  density          code distance and per-step error the same register affords
                   at two packing densities
  frozen           frozen-configuration experiment: survival share per
                   layout-headroom regime
  advantage        chip-size row: per-system coverage, gap to the best
                   feasible result, and qubit-seconds advantage
                   over the best feasible baseline
  matched          time at matched qubits and qubits at matched time,
                   per system, at the baseline's leanest and fastest point
  summary-table    per-system medians vs RushHour (min chip, matched
                   T_success, logical volume, qubit-seconds) + bound gap
  tradeoff-bars    qubit-seconds over the FLASQ bound, split into the space
                   and time factor
  error-budget     per-shot error budget composition vs layout headroom
  hiding-dynamism  top: makespan over the dependency floor + concurrent
                   auxiliary work; bottom: reshape rate and motion share,
                   all against layout headroom
  policies-table   compiler-policy ablations: T_success and reshape
                   ratios to the full compiler, median and worst case
  compile-time-table  absolute compile seconds per system over six
                   benchmarks
  scaling          best-point resource vs circuit size
"""

import csv
import math
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogFormatterSciNotation, NullFormatter

from paper_plotting import (
    COLORS, direction_indicator, disp, figsize, gmean, save, setup,
    times_formatter,
)
# The suite is part of the checkout, wherever the data is read from.
SUITE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "suite")

from plot_paper_pareto import (
    DATA, DS, FEAS, PUREMAGIC_PUBLISHED_ARMS, rows, p_mag, T_CYC, T_REACT, THEME,
    floor_front, liblsqecc_front, litinski_front, load, load_dascot,
    load_liblsqecc, load_lsqca, load_o3ls, load_puremagic, load_taco,
    lsqca_front, o3ls_front, p_cyc, pareto, puremagic_front, staircase,
    taco_front,
)

setup(latex=False)

FROZEN_STYLE = {"color": "#888888", "marker": "o", "linestyle": "--"}


FAMILY_NAMES = {
    "cdkm": "CDKM ripple-carry adder",
    "draper": "Draper QFT adder",
    "modadd": "Modular adder",
    "rgmult": "Multiplier",
    "qft": "QFT",
    "qpeexact": "QPE",
    "hhl": "HHL",
    "qaoa": "QAOA",
    "vqe_real_amp": "VQE",
    "ising1d": "Ising, 1D chain",
    "ising2d": "Ising, 2D lattice",
    "heis1d": "Heisenberg, 1D chain",
    "hubbard1d": "Fermi--Hubbard, 1D chain",
}


def write_benchmark_table(invs):
    """Family-compact LaTeX tabular: one row per benchmark family with its
    qubit sizes and T-count range."""
    families = FAMILY_NAMES
    groups = defaultdict(list)
    for c in invs:
        groups[c.rsplit("_n", 1)[0]].append(c)
    rows = []
    for fam, circs in sorted(groups.items()):
        circs.sort(key=lambda c: (invs[c][0], c))
        ns = [str(invs[c][0]) for c in circs]
        ts = [invs[c][1] for c in circs]
        trange = f"{min(ts):,}" if min(ts) == max(ts) else f"{min(ts):,}--{max(ts):,}"
        rows.append((families.get(fam, fam), ", ".join(ns), trange))
    lines = [r"\begin{tabular*}{\columnwidth}"
             r"{@{\extracolsep{\fill}}lll@{}}", r"\toprule",
             r"benchmark & $n$ & $T$-count \\", r"\midrule"]
    for name, ns, trange in rows:
        lines.append(f"{name} & {ns} & {trange} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    out = os.environ.get("FIG_DIR", "figures")
    with open(os.path.join(out, "benchmarks-table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def load_rows(system, arm=None):
    """Rows of one system's data file; see plot_paper_pareto.rows."""
    return rows(system, arm)


def load_dascot_both():
    """Best-of-both-layouts DASCOT frontiers (compact + sparse pooled)."""
    pts = defaultdict(list)
    for r in load_rows("dascot"):
        if float(r["p_success"]) > FEAS:
            pts[r["circuit"]].append((int(r["phys"]), float(r["t_success_s"])))
    return {c: pareto(p) for c, p in pts.items()}


def baseline_fronts(invs):
    """Every baseline's (phys, T_success) frontier per circuit, one dict per
    system, keyed by the THEME name."""
    o3, lq, pm, ll = load_o3ls(), load_lsqca(), load_puremagic(), load_liblsqecc()
    tc = load_taco()
    out = {
        "Litinski": {c: litinski_front(c) for c in invs},
        "DASCOT": load_dascot_both(),
        "O3LS": {c: o3ls_front(c, o3) for c in invs},
        "LSQCA": {c: lsqca_front(c, lq) for c in invs},
        "PureMagic": {c: puremagic_front(c, pm) for c in invs},
        "liblsqecc": {c: liblsqecc_front(c, ll) for c in invs},
        "TACO": {c: taco_front(c, tc) for c in invs},
    }
    return {name: {c: f for c, f in d.items() if f} for name, d in out.items()}


# ---------------------------------------------------------------- motivation


def motivation_frozen(invs):
    """The single-variable case for runtime reconfiguration: the same
    machine, compiler, and placement, with one change -- the free-space
    configuration is frozen after placement, so operating points that need
    a reshape become uncompilable. Shown as the share of operating points
    surviving the freeze per layout-headroom regime, over the whole
    suite: what freezing removes is the tight regime."""
    fro_sel = defaultdict(set)
    for r in load_rows("rushhour", "static"):
        fro_sel[r["circuit"]].add(r["selector"])
    xs, alive = [], []
    seen = set()
    for r in load_rows("rushhour", "base"):
        key = (r["circuit"], r["selector"])
        if key in seen or r["circuit"] not in invs:
            continue
        seen.add(key)
        xs.append(headroom(r, invs))
        alive.append(r["selector"] in fro_sel[r["circuit"]])
    xs, alive = np.array(xs), np.array(alive, dtype=float)

    edges = (0.0, 1.5, 3.0, 5.0, math.inf)
    labels = ["$<$1.5", "1.5-3", "3-5", "$\\geq$5"]
    share, counts = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (xs >= lo) & (xs < hi)
        share.append(100.0 * alive[sel].mean())
        counts.append(int(sel.sum()))
    print("FROZEN survival per regime:",
          {l.split("\n")[0]: f"{s:.0f}% of {n}"
           for l, s, n in zip(labels, share, counts)})

    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=figsize("single-column", scale_h=0.52))
    ax.bar(x - width / 2, [100.0] * len(labels), width,
           color=THEME["RushHour"]["color"], edgecolor="black",
           linewidth=1.2, zorder=3, label="reconfigurable")
    bars = ax.bar(x + width / 2, share, width, color=FROZEN_STYLE["color"],
                  edgecolor="black", linewidth=1.2, hatch="//", zorder=3,
                  label="frozen")
    ax.bar_label(bars, labels=[f"{s:.0f}%" for s in share], padding=1.5,
                 fontsize=5.5)
    ax.set_ylim(0, 117)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Compilable\npoints [%]")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_xlabel("Tiles per qubit", labelpad=1.5)
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="center left",
              bbox_to_anchor=(-0.02, -0.335), borderaxespad=0,
              handlelength=1.1, handletextpad=0.4, columnspacing=0.8)
    save(fig, "frozen")


MOTIVATION_STATICS = ("LSQCA", "O3LS", "liblsqecc", "PureMagic", "TACO")










def load_baseline_volumes(invs):
    """Minimum logical space-time volume (tiles x timesteps) per (system,
    circuit), over every design point the system offers."""
    out = defaultdict(dict)

    def add(name, c, vol):
        cur = out[name].get(c)
        if cur is None or vol < cur:
            out[name][c] = vol

    for r in load_rows("litinski"):
        add("Litinski", r["circuit"], float(r["tiles"]) * float(r["time_steps"]))
    for system, arm, name, tcol, scol in (
        ("lsqca", None, "LSQCA", "space", "timesteps"),
        ("o3ls", None, "O3LS", "tiles", "time_steps"),
        ("puremagic", PUREMAGIC_PUBLISHED_ARMS, "PureMagic", "n_patches",
         "timesteps"),
    ):
        for r in load_rows(system, arm):
            if name == "PureMagic" and r.get("mode", "puremagic") != "puremagic":
                continue
            add(name, r["circuit"], float(r[tcol]) * float(r[scol]))
    for c, pts in load_liblsqecc().items():
        for tiles, steps, _m, _occ, _q in pts:
            add("liblsqecc", c, tiles * steps)
    for r in load_rows("dascot"):
        add("DASCOT", r["circuit"],
            int(r["bbox_patches"]) * float(r["timespan"]))
    for c, per_dk in load_taco().items():
        for (d, k, _producers), (sched, _m, _dep, q, _busy, factory) in per_dk.items():
            ports = (3 * math.ceil((k - 2) / 2)
                     if factory < 0 and k > 2 else 0)
            tiles = 1.5 * q + 4 * k + ports + max(factory, 0)
            add("TACO", c, tiles * sched / d)
    return out


def _litinski_blocks():
    """Per-circuit list of Litinski's block layouts as (tiles, steps, magic),
    straight from the priced CSV, for the density figure."""
    out = defaultdict(list)
    for r in load_rows("litinski"):
        out[r["circuit"]].append(
            (float(r["tiles"]), float(r["time_steps"]), float(r["n_t"])))
    return out


def _bound_decomposition(invs):
    """Per system and benchmark, the least-qubit-seconds operating point as
    (phys, T_success, total tiles), plus the FLASQ bound's least-qubit-seconds
    point (phys, T_success) per benchmark. Each candidate layout is priced on
    its own through the same pipeline as the fronts, so the winner's footprint,
    makespan, and tile count are recovered. Shared by the density and
    tradeoff-wall figures."""
    from plot_paper_pareto import (
        DS, FEAS, p_mag, T_CYC, T_REACT, v_cult, floor_front, load_lsqca,
        load_o3ls, load_liblsqecc, load_puremagic, load_taco, lsqca_front,
        o3ls_front, liblsqecc_front, puremagic_front, taco_front, p_cyc,
        phys_near_square,
    )
    bound = {}
    for c in invs:
        fl = floor_front(invs[c], False)
        if fl:
            bound[c] = min(fl, key=lambda pt: pt[0] * pt[1])

    sysd = defaultdict(dict)  # name -> {circuit: (phys, T, tiles)}

    def keep(name, c, front, tiles):
        if not front:
            return
        p, t = min(front, key=lambda pt: pt[0] * pt[1])
        cur = sysd[name].get(c)
        if cur is None or p * t < cur[0] * cur[1]:
            sysd[name][c] = (p, t, tiles)

    # RushHour: least-qubit-seconds feasible row per benchmark from the CSV.
    for r in load_rows("rushhour", "base"):
        if float(r["p_success"]) <= FEAS:
            continue
        c = r["circuit"]
        if c not in invs:
            continue
        keep("RushHour", c, [(float(r["phys"]), float(r["t_success_s"]))],
             int(r["bbox_patches"]))

    for name, geom, frontfn in (("LSQCA", load_lsqca(), lsqca_front),
                                ("O3LS", load_o3ls(), o3ls_front),
                                ("liblsqecc", load_liblsqecc(), liblsqecc_front)):
        for c, designs in geom.items():
            if c not in invs:
                continue
            for g in designs:
                keep(name, c, frontfn(c, {c: [g]}), g[0])

    for c, designs in load_puremagic().items():
        if c not in invs:
            continue
        for g in designs:
            keep("PureMagic", c, puremagic_front(c, {c: [g]}), g[0])

    tc = load_taco()
    for c, dk in tc.items():
        if c not in invs:
            continue
        for key, value in dk.items():
            _d, k, _producers = key
            n_reg, factory = value[3], value[5]
            ports = (3 * math.ceil((k - 2) / 2)
                     if factory < 0 and k > 2 else 0)
            tiles = 1.5 * n_reg + 4 * k + ports + max(factory, 0)
            keep("TACO", c, taco_front(c, {c: {key: value}}), tiles)

    for c, blocks in _litinski_blocks().items():
        if c not in invs:
            continue
        for tiles, steps, m in blocks:
            pts = []
            for d in DS:
                l = steps + (T_REACT / (d * T_CYC)) * m
                if l == 0.0:
                    continue
                p = math.exp(-(p_cyc(d) * d * tiles * l + p_mag(d) * m))
                if p <= FEAS:
                    continue
                n_tot = math.ceil(tiles + v_cult(d) * m / l)
                pts.append((phys_near_square(n_tot, d), T_CYC * d * l / p))
            keep("Litinski", c, pts, tiles)

    return bound, sysd


ORDER_BOUND = ["liblsqecc", "LSQCA", "O3LS", "PureMagic", "Litinski", "TACO",
               "RushHour"]




# ---------------------------------------------------------------- evaluation


def matched_ratio(base_front, rh_front):
    """Median T_success ratio over the baseline's frontier points, each
    matched against the best RushHour point at no more physical qubits."""
    ratios = []
    for phys_b, ts_b in base_front:
        cover = [ts for p, ts in rh_front if p <= phys_b]
        if cover:
            ratios.append(ts_b / min(cover))
    if not ratios:
        return None
    ratios.sort()
    return ratios[len(ratios) // 2]


def eps_split(r):
    d = int(r["d"])
    pb = d * p_cyc(d)
    idle = pb * float(r["idle_blocks"]) * float(r["stretch"])
    merge = pb * float(r["merge_blocks"])
    motion = pb * float(r["motion_blocks"])
    react = pb * float(r["magic_count"]) * (T_REACT / (d * T_CYC))
    magic = p_mag(d) * float(r["magic_count"])
    tot = idle + merge + motion + react + magic
    return [x / tot for x in (idle, magic, merge, react, motion)]


def headroom(r, invs):
    """Tiles per qubit of one sweep row, from its layout
    selector (the n x m rectangle the program was compiled onto)."""
    n, m = map(int, r["selector"].split(":")[0].split("x"))
    return n * m / invs[r["circuit"]][0]


# Largest instance of six benchmark families, one bar group each.
COMPILE_TIME_CIRCUITS = [
    "draper_n80", "heis1d_n64", "ising2d_n100",
    "qaoa_n80", "qft_n96", "rgmult_n40",
]






def eval_advantage(invs, rh_fronts, base):
    """The chip-size sweep in one row, all panels against chip size over
    each benchmark's physical minimum. (a) Share of the suite each system
    completes. (b) Per system, the median ratio of its own T_success to
    the best any system achieves at that budget; infeasible benchmarks
    count as unbounded, so a curve exists only where the system completes
    at least half the suite. (c) Qubit-seconds of the best feasible
    baseline over RushHour's at that budget (median, quartile band); in
    the shaded region the median benchmark has no feasible baseline."""
    from matplotlib.patches import Patch
    from plot_paper_pareto import floor_front
    names = ("TACO", "DASCOT", "Litinski", "O3LS", "LSQCA", "PureMagic",
             "liblsqecc")
    bound_min = {c: floor_front(invs[c], False)[0][0] for c in invs}
    ks = np.geomspace(1.0, 5.0, 60)

    def best_at(front, budget, key):
        vals = [key(p, t) for p, t in front if p <= budget]
        return min(vals) if vals else None

    # manual layout: two stacked figure legends plus a centered x-label
    # need fixed margins, which the constrained-layout engine would rewrite
    plt.rcParams["figure.constrained_layout.use"] = False
    fig = plt.figure(figsize=figsize("double-column", scale_h=0.95))
    ax_cov, ax_s, ax_qs = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.067, right=0.988, top=0.87, bottom=0.34,
                        wspace=0.48)

    # -- (a) per-system coverage; the fill between RushHour's curve and the
    # baselines' upper envelope is the coverage no competing system offers --
    cov_of = {}
    for name, fronts in [("RushHour", rh_fronts)] + \
            [(n, base.get(n, {})) for n in
             ("LSQCA", "TACO", "Litinski", "O3LS", "liblsqecc", "PureMagic",
              "DASCOT")]:
        cov = [100.0 * sum(1 for c in bound_min
                           if fronts.get(c)
                           and fronts[c][0][0] <= k * bound_min[c]) /
               len(bound_min) for k in ks]
        cov_of[name] = np.asarray(cov)
        st = THEME[name]
        hero = name == "RushHour"
        ax_cov.plot(ks, cov, color=st["color"], linestyle=st["linestyle"],
                    linewidth=st.get("lw", 1.1), label=disp(name),
                    marker=st["marker"] or None, markevery=9,
                    markersize=3.0 if hero else 2.4,
                    zorder=5 if hero else 2)
    base_env = np.max([v for n, v in cov_of.items() if n != "RushHour"],
                      axis=0)
    ax_cov.fill_between(ks, base_env, cov_of["RushHour"],
                        where=cov_of["RushHour"] >= base_env,
                        color="#00C8FF", alpha=0.35,
                        linewidth=0, zorder=1)
    ax_cov.set_ylim(0, 103)
    ax_cov.set_ylabel(r"Benchmarks completable [%]")
    ax_cov.set_title("(a) benchmarks completable", fontsize=6.5,
                     loc="left")

    # -- (b) gap to the best feasible result: per system, the median ratio
    # of its own T_success to the best any system achieves at that budget;
    # an infeasible benchmark counts as unbounded, so a curve exists only
    # where the system completes at least half the suite --
    order = ["LSQCA", "TACO", "Litinski", "O3LS", "liblsqecc", "PureMagic",
             "DASCOT", "RushHour"]
    fronts_of = {"RushHour": rh_fronts,
                 **{n: base.get(n, {}) for n in names}}
    best_all = {}
    for c in invs:
        best_all[c] = [None] * len(ks)
        for i, k in enumerate(ks):
            vals = [best_at(f.get(c, []), k * bound_min[c],
                            lambda p, t: t) for f in fronts_of.values()]
            vals = [v for v in vals if v is not None]
            best_all[c][i] = min(vals) if vals else None
    for name in order:
        med = []
        for i, k in enumerate(ks):
            regs = []
            for c in invs:
                if best_all[c][i] is None:
                    continue
                v = best_at(fronts_of[name].get(c, []), k * bound_min[c],
                            lambda p, t: t)
                regs.append(v / best_all[c][i] if v is not None else np.inf)
            r = np.sort(regs)
            med.append(r[int(math.ceil(0.5 * len(r))) - 1]
                       if len(r) else np.inf)
        med = np.array(med)
        finite = np.isfinite(med)
        st = THEME[name]
        hero = name == "RushHour"
        if hero:
            # bootstrap CI95 of the suite median, hero curve only
            mat = np.full((len(invs), len(ks)), np.nan)
            for ci, c in enumerate(invs):
                for i, k in enumerate(ks):
                    if best_all[c][i] is None:
                        continue
                    v = best_at(fronts_of[name].get(c, []),
                                k * bound_min[c], lambda p, t: t)
                    mat[ci, i] = (v / best_all[c][i] if v is not None
                                  else np.inf)
            rng = np.random.default_rng(7)
            idx = rng.integers(0, len(mat), size=(400, len(mat)))
            with np.errstate(invalid="ignore"):
                boots = np.nanmedian(mat[idx], axis=1)
                lo = np.nanpercentile(boots, 2.5, axis=0)
                hi = np.nanpercentile(boots, 97.5, axis=0)
            band = finite & np.isfinite(lo) & np.isfinite(hi)
            ax_s.fill_between(ks[band], lo[band], hi[band],
                              color=st["color"], alpha=0.20, linewidth=0,
                              zorder=3)
        ax_s.plot(ks[finite], med[finite], color=st["color"],
                  linestyle=st["linestyle"], linewidth=st.get("lw", 1.1),
                  marker=st["marker"] or None, markevery=9,
                  markersize=3.0 if hero else 2.4,
                  zorder=5 if hero else 2)
    ax_s.axhline(1.0, color="gray", linestyle=":", linewidth=0.8, zorder=0)
    ax_s.set_yscale("log")
    ax_s.set_ylim(0.9, 30)
    ax_s.set_yticks([1, 2, 5, 10, 20])
    ax_s.set_yticklabels([r"$1\times$", r"$2\times$", r"$5\times$",
                          r"$10\times$", r"$20\times$"])
    ax_s.yaxis.set_minor_formatter(NullFormatter())
    ax_s.set_ylabel("Own $T_{\\mathrm{succ}}$ / best\nfeasible [median]")
    ax_s.set_title("(b) gap to best feasible result", fontsize=6.5,
                   loc="left")

    # -- (b, c) advantage over the best feasible baseline --
    # shading boundaries: where the median benchmark becomes feasible for
    # RushHour at all, and where it gains its first feasible baseline
    rh_ok = [sum(1 for c in invs
                 if any(p <= k * bound_min[c]
                        for p, _ in rh_fronts.get(c, [])))
             for k in ks]
    x_rh = next((k for k, n in zip(ks, rh_ok) if n >= len(invs) / 2),
                ks[0])
    ylim_top = 10.0
    for ax, key, ylab, title in (
            (ax_qs, lambda p, t: p * t,
             f"Best baseline qubit-sec.\nvs. {disp('RushHour')}",
             "(c) qubit-seconds advantage"),):
        # suite-wide ratio: a benchmark with no feasible baseline while
        # RushHour runs counts as unbounded, so the median is only defined
        # once half the suite is comparable -- the shaded band to its left
        med, q1, q3 = [], [], []
        for k in ks:
            ratios = []
            for c, rf in rh_fronts.items():
                budget = k * bound_min[c]
                rh_v = best_at(rf, budget, key)
                if rh_v is None:
                    continue
                bv = [best_at(base[n][c], budget, key)
                      for n in names if c in base.get(n, {})]
                bv = [x for x in bv if x is not None]
                ratios.append(min(bv) / rh_v if bv else np.inf)
            # nearest-rank percentiles: well-defined over inf, and numpy
            # would warn on the inf-inf interpolation step
            r = np.sort(ratios) if ratios else np.array([])

            def pct(p_):
                return r[min(len(r) - 1, int(math.ceil(p_ / 100 * len(r))))] \
                    if len(r) else np.nan
            med.append(pct(50))
            q1.append(pct(25))
            q3.append(pct(75))
        med, q1, q3 = np.array(med), np.array(q1), np.array(q3)
        finite = np.isfinite(med)
        x_split = ks[finite][0] if finite.any() else ks[-1]
        ax.axvspan(ks[0], x_rh, color="#F2F2F2", linewidth=0, zorder=0)
        ax.axvspan(x_rh, x_split, color="#00C8FF", alpha=0.35, linewidth=0,
                   zorder=0)
        ax.text(math.sqrt(ks[0] * x_rh), 2.6, "no system", fontsize=5.5,
                color="0.45", ha="center", va="center", rotation=90)
        ax.text(math.sqrt(x_rh * x_split), 2.6, f"only {disp('RushHour')}",
                fontsize=5.5, color="#0077BB", ha="center", va="center",
                rotation=90)
        q3c = np.where(np.isfinite(q3), q3, ylim_top)
        q1c = np.where(np.isfinite(q1), q1, ylim_top)
        ax.fill_between(ks[finite], q1c[finite], q3c[finite], color="#0077BB",
                        alpha=0.2, linewidth=0, zorder=1)
        ax.plot(ks[finite], med[finite], color="#0077BB", marker="o",
                markersize=2.2, linewidth=1.5, zorder=4)
        if finite.any():
            ax.plot([x_split, x_split], [med[finite][0], ylim_top],
                    color="#0077BB", linewidth=1.5, zorder=4)
        ax.axhline(1.0, color="gray", linestyle=":", linewidth=0.8, zorder=0)
        ax.set_yscale("log")
        ax.set_ylim(0.7, ylim_top)
        ax.set_yticks([1, 2, 5, 10])
        ax.set_yticklabels([r"$1\times$", r"$2\times$", r"$5\times$", r"$10\times$"])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=6.5, loc="left")

    for ax in (ax_cov, ax_s, ax_qs):
        ax.set_xscale("log")
        ax.set_xticks([1, 1.5, 2, 3, 5])
        ax.set_xticklabels([r"$1\times$", r"$1.5\times$", r"$2\times$", r"$3\times$", r"$5\times$"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(1.0, 5.0)
    fig.supxlabel("Chip size / physical minimum per benchmark",
                  fontsize=8, y=0.105)
    fig.legend(*ax_cov.get_legend_handles_labels(), frameon=False,
               fontsize=5.5, ncol=8, loc="lower center",
               bbox_to_anchor=(0.5, 0.005), columnspacing=1.4,
               handlelength=1.3, handletextpad=0.4)
    save(fig, "advantage")
    plt.rcParams["figure.constrained_layout.use"] = True







ROW_TINT = r"\rowcolor[HTML]{E4EEF8}"


def _sev_cell(v, vmax=90.0):
    """Cell background deepening with the ratio on a log scale: white at
    1x and below, a soft red at vmax."""
    if v is None or v <= 1.0:
        return ""
    t = min(1.0, math.log(v) / math.log(vmax))
    r = round(255 - t * (255 - 231))
    g = round(255 - t * (255 - 158))
    b = round(255 - t * (255 - 160))
    return f"\\cellcolor[HTML]{{{r:02X}{g:02X}{b:02X}}}"








def write_summary_table(invs, rh_fronts, base, rh_cxt):
    """Head-to-head LaTeX summary: per system, the median ratio to RushHour
    in minimum feasible chip, T_success at matched qubits, logical volume,
    and physical qubit-seconds, plus the geomean gap to the FLASQ bound
    split into its space and time factor. DASCOT is measured against the
    CX+T sweep."""
    systems = ["liblsqecc", "LSQCA", "O3LS", "PureMagic", "Litinski",
               "DASCOT", "TACO"]
    base_vol = load_baseline_volumes(invs)
    # Min feasible logical volume per circuit. Every distance row carries its
    # occupancy class's own timespan, so the minimum runs over feasible rows
    # rather than a first-row dedup (which would pick the heaviest class).
    rh_vol = {}
    for r in load_rows("rushhour", "base"):
        if float(r["p_success"]) <= FEAS:
            continue
        v = int(r["bbox_patches"]) * float(r["timespan"])
        c = r["circuit"]
        if c not in rh_vol or v < rh_vol[c]:
            rh_vol[c] = v
    bound, sysd = _bound_decomposition(invs)

    def med(vals):
        return float(np.median(vals))

    rows = []
    for name in systems:
        rf = rh_cxt if name == "DASCOT" else rh_fronts
        chip = med([base[name][c][0][0] / rf[c][0][0]
                    for c in base.get(name, {}) if c in rf])
        mt = [matched_ratio(f, rf[c]) for c, f in base.get(name, {}).items()
              if c in rf]
        mt = med([v for v in mt if v is not None])
        # qubits at matched time, at the design's fastest frontier point;
        # undefined where that time is beyond RushHour's frontier
        qm = []
        for c, f in base.get(name, {}).items():
            if c not in rf:
                continue
            p_b, t_b = f[-1]
            cover = [p for p, t in rf[c] if t <= t_b]
            if cover:
                qm.append(p_b / min(cover))
        qm = med(qm) if qm else None
        lg = med([base_vol[name][c] / rh_vol[c]
                  for c in base_vol.get(name, {}) if c in rh_vol])
        qs = med([min(p * t for p, t in f) / min(p * t for p, t in rh_fronts[c])
                  for c, f in base.get(name, {}).items() if c in rh_fronts])
        d = sysd.get(name, {})
        if d:
            gs = gmean([p / bound[c][0] for c, (p, t, _) in d.items()
                        if c in bound])
            gt = gmean([t / bound[c][1] for c, (p, t, _) in d.items()
                        if c in bound])
            gap = gs * gt
        else:
            gap = None          # not priced against the Clifford+T bound
        rows.append((name, chip, mt, qm, lg, qs, gap))
    rows.sort(key=lambda r: r[5], reverse=True)
    d = sysd["RushHour"]
    gs = gmean([p / bound[c][0] for c, (p, t, _) in d.items() if c in bound])
    gt = gmean([t / bound[c][1] for c, (p, t, _) in d.items() if c in bound])
    rows.append(("RushHour", 1.0, 1.0, 1.0, 1.0, 1.0, gs * gt))

    rh_gap = gs * gt

    def fmt(v):
        if v is None:
            return "--"
        return _sev_cell(v) + f"${v:.1f}\\times$"

    def fmt_gap(v):
        # colored by the ratio to RushHour's own gap; parity stays white
        if v is None:
            return "--"
        ratio = v / rh_gap
        cell = "" if ratio <= 1.1 else _sev_cell(ratio)
        return cell + f"${v:.1f}\\times$"

    lines = [r"\begin{tabularx}{\columnwidth}"
             r"{l*{6}{>{\centering\arraybackslash}X}}", r"\toprule",
             r"% & \multicolumn{5}{c}{median vs.\ \rush{}} & \\"
             r"\cmidrule(lr){2-6}",
             r"system & min chip & $T_{\mathrm{succ}}$ & qubits & "
             r"log.\ vol.\ & \mbox{qubit-s} & bound gap \\", r"\midrule"]
    for name, chip, mt, qm, lg, qs, gap in rows:
        if name == "RushHour":
            vals = [f"${v:.1f}\\times$" for v in (chip, mt, qm, lg, qs, gap)]
            lines.append(ROW_TINT + r"\textbf{" + disp("RushHour") + r"} & "
                         + " & ".join(vals) + r" \\")
        else:
            vals = [fmt(chip), fmt(mt), fmt(qm), fmt(lg), fmt(qs),
                    fmt_gap(gap)]
            lines.append(name + " & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    out = os.environ.get("FIG_DIR", "figures")
    with open(os.path.join(out, "summary-table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")






APPENDIX_SYSTEMS = ["TACO", "LSQCA", "liblsqecc", "O3LS", "PureMagic",
                    "DASCOT", "Litinski"]
APPENDIX_HEADS = {"liblsqecc": "liblsq.", "PureMagic": "PureM."}








PROFILED_T_REACT = 10e-6


def _repriced_points(sweep, p_move=0.0):
    """(circuit -> [(phys, T_success)]) re-priced from a sweep, given as
    its (system, arm), under
    the noise constants currently set on plot_paper_pareto. The measured
    reaction surplus (reaction-exact makespan minus the unstretched span,
    profiled at PROFILED_T_REACT) is scaled linearly in t_react and
    lower-bounded by the depth floor t_react * meas_depth; at the
    profiled clock this reproduces the sweep's numbers exactly, and the
    exact makespan is convex in t_react, so the scaling overstates the
    makespan below the profiled clock and understates it above.

    `p_move` adds physical error on tiles a patch slides across, so the
    motion volume is charged d*p_cyc(d, p_move) per block instead of the
    resting rate (the Rust estimator's NoiseParams.p_move)."""
    import plot_paper_pareto as ppa
    pts = defaultdict(list)
    for r in load_rows(*sweep):
        d = int(r["d"])
        m = float(r["magic_count"])
        span = float(r["timespan"])
        if span <= 0:
            continue
        tr = ppa.T_REACT / (d * ppa.T_CYC)
        surplus = max(0.0, float(r["timesteps"]) - span)
        steps = max(span + surplus * (ppa.T_REACT / PROFILED_T_REACT),
                    tr * float(r["meas_depth"]))
        stretch = steps / span
        eps = (d * ppa.p_cyc(d) * (float(r["idle_blocks"]) * stretch
                                   + float(r["merge_blocks"])
                                   + m * tr)
               + d * ppa.p_cyc(d, p_move) * float(r["motion_blocks"])
               + ppa.p_mag(d) * m)
        if math.exp(-eps) <= FEAS:
            continue
        t = ppa.T_CYC * d * steps / math.exp(-eps)
        pts[r["circuit"]].append((int(r["phys"]), t))
    return pts














# The sensitivity arms: (reaction time, physical error rate, motion
# penalty, RushHour sweep). The two-round walking rate is an arm of its
# own, compiled at that rate rather than re-priced.
SENSITIVITY_SYSTEMS = ["liblsqecc", "Litinski", "DASCOT", "O3LS",
                       "PureMagic", "LSQCA", "TACO"]
SENSITIVITY_RH = ("rushhour", "base")
SENSITIVITY_RH2 = ("rushhour", "reconf2")
SENSITIVITY_SETTINGS = [
    (1e-6, 1e-3, 0.0, SENSITIVITY_RH), (10e-6, 1e-3, 0.0, SENSITIVITY_RH),
    (100e-6, 1e-3, 0.0, SENSITIVITY_RH), (1e-6, 5e-4, 0.0, SENSITIVITY_RH),
    (10e-6, 5e-4, 0.0, SENSITIVITY_RH), (100e-6, 5e-4, 0.0, SENSITIVITY_RH),
    (10e-6, 1e-3, 1e-3, SENSITIVITY_RH), (10e-6, 1e-3, 2e-3, SENSITIVITY_RH),
    (10e-6, 1e-3, 0.0, SENSITIVITY_RH2),
]


def sensitivity_arms(invs):
    """Headline aggregates re-priced under varied physics: reaction time
    t_react, physical error rate p_phys, and motion penalty p_move (extra
    physical error on tiles a patch slides across -- only RushHour's
    schedules contain motion, so the penalty prices exclusively against
    RushHour). Every system, the FLASQ bound, and RushHour are re-priced
    through the same pipeline per setting -- RushHour, DASCOT, and the
    CX+T sweep from their raw exposure columns, the analytic designs
    through their front constructors.

    The last arm is the walking-rate one: McEwen et al. prove one lattice
    site per two logical rounds, so it re-prices the whole table against a
    RushHour sweep compiled at that rate (the `reconf2` arm)
    rather than the one-round schedule assumed everywhere else. Only
    RushHour's own sweep changes -- no baseline walks -- and the CX+T
    sweep behind the DASCOT column has no two-round counterpart, so that
    one column stays at the one-round rate.

    Returns one dict per arm: its setting, the per-system medians of
    T_success at matched qubits and of qubit-seconds, RushHour's and the
    best baseline's geomean gap to the bound, and the chip budget at which
    each covers the suite (None past the 12x end of the grid)."""
    import plot_paper_pareto as ppa
    systems = SENSITIVITY_SYSTEMS
    defaults = (ppa.T_REACT, ppa.P_PHYS, 0.0, SENSITIVITY_RH)
    arms = []
    try:
        for tr_s, pp_, pm_, rh_csv in SENSITIVITY_SETTINGS:
            ppa.T_REACT, ppa.P_PHYS = tr_s, pp_
            rh = {c: pareto(v) for c, v in
                  _repriced_points(rh_csv, pm_).items()}
            cxt = {c: pareto(v) for c, v in
                   _repriced_points(("rushhour", "cxt"),
                                    pm_).items()} or rh
            base = baseline_fronts(invs)
            das = defaultdict(list)
            for arm in ("compact", "sparse"):
                for c, v in _repriced_points(("dascot", arm), pm_).items():
                    das[c].extend(v)
            base["DASCOT"] = {c: pareto(v) for c, v in das.items()}

            mt, qs = {}, {}
            for name in systems:
                rf = cxt if name == "DASCOT" else rh
                v = [matched_ratio(f, rf[c])
                     for c, f in base.get(name, {}).items() if c in rf]
                v = [x for x in v if x is not None]
                if v:
                    mt[name] = float(np.median(v))
                w = [min(p * t for p, t in f) /
                     min(p * t for p, t in rh[c])
                     for c, f in base.get(name, {}).items() if c in rh]
                if w:
                    qs[name] = float(np.median(w))

            floors = {}
            for c in rh:
                fl = ppa.floor_front(invs[c], False)
                if fl:
                    floors[c] = min(p * t for p, t in fl)
            rh_gap = gmean([min(p * t for p, t in rh[c]) / floors[c]
                            for c in rh if c in floors])
            base_gap = min(
                gmean([min(p * t for p, t in f) / floors[c]
                       for c, f in base[name].items() if c in floors])
                for name in systems if name != "DASCOT" and base.get(name))

            bmin = {}
            for c in invs:
                fl = ppa.floor_front(invs[c], False)
                if fl:
                    bmin[c] = fl[0][0]
            ks = np.geomspace(1.0, 12.0, 240)

            def k100(fronts):
                for k in ks:
                    if all(fronts.get(c) and fronts[c][0][0] <= k * bmin[c]
                           for c in bmin):
                        return k
                return None

            arms.append({
                "setting": (tr_s, pp_, pm_, rh_csv),
                "default": (tr_s, pp_, pm_, rh_csv) == defaults,
                "matched": mt, "qubit_seconds": qs,
                "rh_gap": rh_gap, "base_gap": base_gap,
                "rh_k": k100(rh),
                "base_k": min((k for k in (k100(base.get(n, {}))
                                           for n in systems)
                               if k is not None), default=None),
            })
    finally:
        ppa.T_REACT, ppa.P_PHYS = defaults[0], defaults[1]
    return arms


def write_sensitivity_table(invs):
    """The sensitivity arms of ``sensitivity_arms`` as a LaTeX tabular: one
    row per arm, each reporting the per-system ranges, the bound gap, and
    the suite-coverage budget."""
    lines = [r"\begin{tabularx}{\columnwidth}"
             r"{lll*{4}{>{\centering\arraybackslash}X}}", r"\toprule",
             r"$t_r$ & $p_{\mathrm{ph}}$ & $p_{\mathrm{mv}}$ & "
             r"$T$ [$\times$] & "
             r"qubit-s [$\times$] & gap [$\times$] & "
             r"cover.\ [$\times$] \\",
             r"\midrule"]

    def rng(v):
        return f"{min(v):.1f}--{max(v):.1f}" if v else "--"

    def kfmt(k):
        return f"{k:.1f}" if k is not None else "${>}12$"

    for arm in sensitivity_arms(invs):
        tr_s, pp_, pm_, rh_csv = arm["setting"]
        mt, qs = arm["matched"].values(), arm["qubit_seconds"].values()
        print(f"SENS tr={tr_s*1e6:.0f}us p={pp_:g} pm={pm_:g} "
              f"sweep={rh_csv}: "
              f"matched {min(mt):.2f}-{max(mt):.2f} "
              f"qs {min(qs):.2f}-{max(qs):.2f} "
              f"gap {arm['rh_gap']:.2f} ({arm['base_gap']:.2f}) "
              f"cov {arm['rh_k']} ({arm['base_k']})")
        tr_lbl = f"${tr_s * 1e6:.0f}\\,\\mu$s"
        pp_lbl = (r"$10^{-3}$" if pp_ == 1e-3
                  else r"$5{\cdot}10^{-4}$")
        pm_mult = pm_ / pp_
        pm_lbl = ("0" if pm_ == 0.0
                  else r"$p_{\mathrm{ph}}$" if pm_mult == 1.0
                  else f"${pm_mult:.0f}p_{{\\mathrm{{ph}}}}$")
        gap_cell = _sev_cell(arm["rh_gap"], vmax=25.0)
        # The walking-rate arm varies the sweep, not the physics, so it
        # spans the three physics columns with its own label instead.
        head = (r"\multicolumn{3}{l}{2 rounds/slide (proven rate)}"
                if rh_csv == SENSITIVITY_RH2
                else f"{tr_lbl} & {pp_lbl} & {pm_lbl}")
        row = (f"{head} & "
               f"{rng(list(arm['matched'].values()))} & "
               f"{rng(list(arm['qubit_seconds'].values()))} & "
               f"{gap_cell}{arm['rh_gap']:.1f} ({arm['base_gap']:.1f}) & "
               f"{kfmt(arm['rh_k'])} ({kfmt(arm['base_k'])})")
        if arm["default"]:
            row = ROW_TINT + row
        lines.append(row + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    out = os.environ.get("FIG_DIR", "figures")
    with open(os.path.join(out, "sensitivity-table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")




"""Short family labels for the gap panels, keyed by the benchmark name prefix
before the `_n<width>` suffix."""
GAP_FAMILY_LABELS = {
    "vqe_real_amp": "VQE", "hhl": "HHL", "qaoa": "QAOA", "qft": "QFT",
    "qpeexact": "QPE", "heis1d": "Heis.", "ising1d": "Ising 1D",
    "ising2d": "Ising 2D", "hubbard1d": "Hubbard", "draper": "Draper",
    "rgmult": "Mult.", "cdkm": "CDKM", "modadd": "ModAdd",
}

GAP_SYSTEMS = ["RushHour", "TACO", "PureMagic", "Litinski", "O3LS", "LSQCA",
               "liblsqecc"]








def eval_cost_overview(invs, rh_fronts):
    """Cost against the field and against the bound, side by side.
    (a) per benchmark family, each system's least qubit-seconds over the least
    of any system on that circuit, so the best design of each family sits at
    1x and the bars read as how much more the others cost.
    (b) the suite-pooled distance to the FLASQ bound, factored: the solid
    segment spans 1x to the space factor and the hatched segment on to the
    total, so the bar end is the qubit-seconds gap. DASCOT is omitted from
    both: it compiles CX+T inputs, incomparable to the Clifford+T bound."""
    from matplotlib.patches import Patch
    bound, sysd = _bound_decomposition(invs)

    qs = {}
    for name in GAP_SYSTEMS:
        for c, (p, t, _) in sysd.get(name, {}).items():
            if c in bound:
                qs.setdefault(c, {})[name] = p * t
    rel = {c: {n: v / min(e.values()) for n, v in e.items()}
           for c, e in qs.items() if e}
    best = {}
    for c, e in rel.items():
        fam = c.rsplit("_n", 1)[0]
        key = (len(e), int(c.rsplit("_n", 1)[1]))
        if fam not in best or key > best[fam][0]:
            best[fam] = (key, c)
    circuits = sorted((c for _, c in best.values()),
                      key=lambda c: rel[c].get("RushHour", float("inf")))

    rows = []
    for name in GAP_SYSTEMS:
        d = sysd.get(name, {})
        xs = [p / bound[c][0] for c, (p, t, _) in d.items() if c in bound]
        ys = [t / bound[c][1] for c, (p, t, _) in d.items() if c in bound]
        if xs:
            rows.append((name, gmean(xs), gmean(ys)))
    rows.sort(key=lambda r: r[1] * r[2])
    rows.sort(key=lambda r: r[0] != "RushHour")  # RushHour pinned to the bottom row

    fig = plt.figure(figsize=figsize("double-column", scale_h=0.70))
    gs_ = fig.add_gridspec(1, 2, width_ratios=[2.05, 1], wspace=0.04)
    ax_f, ax_b = fig.add_subplot(gs_[0]), fig.add_subplot(gs_[1])

    x = np.arange(len(circuits))
    width = 0.84 / len(GAP_SYSTEMS)
    for i, name in enumerate(GAP_SYSTEMS):
        vals = [rel[c].get(name, np.nan) for c in circuits]
        ax_f.bar(x + (i - (len(GAP_SYSTEMS) - 1) / 2) * width, vals, width,
                 label=disp(name), color=THEME[name]["color"], edgecolor="black",
                 linewidth=0.3, zorder=2)
    ax_f.axhline(1.0, color="#555555", linewidth=0.7, zorder=3)
    ax_f.set_yscale("log")
    ax_f.set_ylim(0.55, 200)
    ax_f.yaxis.set_major_formatter(times_formatter())
    ax_f.grid(True, axis="y", linewidth=0.4, alpha=0.5, zorder=0)
    ax_f.grid(False, axis="x")
    ax_f.set_xticks(x)
    ax_f.set_xticklabels(
        [GAP_FAMILY_LABELS.get(c.rsplit("_n", 1)[0], c) for c in circuits],
        fontsize=6, rotation=30, ha="right", rotation_mode="anchor")
    ax_f.set_xlim(-0.5, len(circuits) - 0.5)
    ax_f.set_ylabel("(a) vs. the best system")

    c_space, c_time = "#4C72B0", "#C44E52"
    for i, (name, sp, tm) in enumerate(rows):
        ax_b.barh(i, sp - 1, left=1, color=c_space, edgecolor="black",
                  linewidth=0.9, height=0.66, zorder=3)
        ax_b.barh(i, sp * tm - sp, left=sp, color=c_time, edgecolor="black",
                  linewidth=0.9, height=0.66, hatch="///", zorder=3)
        ax_b.text(sp * tm * 1.10, i, f"{sp * tm:.0f}" + r"$\times$",
                  fontsize=5.8, va="center", ha="left",
                  fontweight="bold" if name == "RushHour" else "normal")
    ax_b.axvline(1, color="#555555", linewidth=0.8, zorder=4)
    ax_b.set_xscale("log")
    ax_b.set_xlim(1, 130)
    ax_b.set_ylim(-0.6, len(rows) - 0.4)
    ax_b.set_yticks(range(len(rows)))
    ax_b.set_yticklabels([disp(n) for n, _, _ in rows], fontsize=6)
    for lbl, (name, _, _) in zip(ax_b.get_yticklabels(), rows):
        if name == "RushHour":
            lbl.set_fontweight("bold")
            lbl.set_color(THEME["RushHour"]["color"])
    ax_b.set_xticks([1, 10, 100])
    ax_b.set_xticklabels([r"$1\times$", r"$10\times$", r"$100\times$"],
                         fontsize=6)
    ax_b.xaxis.set_minor_formatter(NullFormatter())
    ax_b.grid(False, axis="y")
    ax_b.set_xlabel("(b) vs. the FLASQ bound", fontsize=6.5)

    ax_f.legend(handles=[Patch(facecolor=THEME[n]["color"], edgecolor="black",
                               linewidth=0.3, label=disp(n)) for n in GAP_SYSTEMS],
                frameon=False, fontsize=5.2, ncol=len(GAP_SYSTEMS),
                loc="upper right", columnspacing=0.6, handlelength=0.9,
                handletextpad=0.35,
                labelspacing=0.25, borderaxespad=0.2)
    ax_b.legend(handles=[Patch(facecolor=c_space, edgecolor="black",
                               linewidth=0.9, label="space"),
                         Patch(facecolor=c_time, hatch="///",
                               edgecolor="black", linewidth=0.9,
                               label="time")],
                frameon=False, fontsize=5.8, loc="lower right",
                handlelength=1.0, handletextpad=0.4, labelspacing=0.25,
                borderaxespad=0.3)
    save(fig, "cost-overview")




def eval_compile_cdf(invs, rh_fronts):
    """How long a compile takes, as a distribution over the whole sweep. One
    point per independent compile: the sweep times a program once per (region,
    placement, occupancy class) and copies that time to every distance row of
    the class, so rows are deduped on (circuit, selector, compile_s) first."""
    seen, ts = set(), []
    for r in load_rows("rushhour", "base"):
        if not r.get("compile_s"):
            continue
        key = (r["circuit"], r["selector"], r["compile_s"])
        if key in seen:
            continue
        seen.add(key)
        ts.append(float(r["compile_s"]))
    ts = np.sort(np.array(ts))
    frac = 100.0 * np.arange(1, len(ts) + 1) / len(ts)

    fig, ax = plt.subplots(figsize=figsize("single-column", scale_h=0.52))
    ax.plot(ts, frac, color=THEME["RushHour"]["color"], linewidth=1.8,
            zorder=3)
    med = float(np.median(ts))
    p99 = float(np.percentile(ts, 99))
    for v in (med, p99):
        ax.axvline(v, color="0.5", linestyle=":", linewidth=0.7, zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(ts.min(), ts.max() * 1.1)
    ax.set_ylim(0, 101)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(True, axis="y", linewidth=0.4, alpha=0.5, zorder=0)
    ax.set_xlabel("compile time [s]", fontsize=6.5)
    ax.set_ylabel("compiles [%]", fontsize=6.5)
    ax.tick_params(labelsize=6)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.annotate(f"median\n{med:.1f} s", xy=(med, 8), xytext=(3, 0),
                textcoords="offset points", fontsize=5.8, color="0.35",
                va="bottom")
    ax.annotate(f"99% under {p99:.0f} s", xy=(p99, 62), xytext=(-4, 0),
                textcoords="offset points", fontsize=5.8, color="0.35",
                ha="right", va="center")
    print(f"compile-cdf: n={len(ts)} median={med:.2f} p99={p99:.1f}")
    save(fig, "compile-cdf")


# Error-budget mechanisms, in the order eps_split returns them.
ERROR_COMPONENTS = ["idle", "magic", "merge", "reaction", "motion"]


def error_budget_bins(invs, rh_fronts):
    """The error-budget figure's series: the per-shot error budget split by
    mechanism over the operating points on each circuit's (phys, T_success)
    frontier (the points the architecture exposes; dominated sweep points
    are excluded), binned by tiles per qubit. Within each bin the median
    share per mechanism is taken and the shares renormalized to 100%.

    Returns the geometric bin centres and one row of percentages per
    ERROR_COMPONENTS entry."""
    on_front = {(c, p, t) for c, front in rh_fronts.items()
                for p, t in front}
    xs, shares = [], []
    for r in load_rows("rushhour", "base"):
        if float(r["p_success"]) <= FEAS or r["circuit"] not in invs:
            continue
        if (r["circuit"], int(r["phys"]),
                float(r["t_success_s"])) not in on_front:
            continue
        xs.append(headroom(r, invs))
        shares.append(eps_split(r))
    xs, shares = np.array(xs), np.array(shares)

    bins = np.geomspace(max(xs.min(), 0.9), min(xs.max(), 10.0), 10)
    bx, med = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (xs >= lo) & (xs < hi)
        if sel.sum() >= 8:
            m = np.median(shares[sel], axis=0)
            bx.append(math.sqrt(lo * hi))
            med.append(100 * m / m.sum())
    return bins, bx, np.array(med).T


def eval_error_budget(invs, rh_fronts):
    """Composition of the per-shot error budget against layout headroom."""
    from matplotlib.patches import Patch
    comps = ERROR_COMPONENTS
    colors = ["#7C97AE", "#DDAA33", "#228833", "#66AACC", "#CC3311"]
    hatches = ["", "///", "xxx", "...", ""]
    bins, bx, med = error_budget_bins(invs, rh_fronts)
    # hold the outermost bins to the axis edges so the stack fills the range
    bx = [bins[0]] + bx + [bins[-1]]
    med = np.column_stack([med[:, 0], med, med[:, -1]])

    fig, ax = plt.subplots(figsize=figsize("single-column", scale_h=0.62))
    print("caption-stat error-budget: idle max %.0f%%, merge max %.1f%%, motion max %.2f%%" % (med[0].max(), med[2].max(), med[4].max()))
    polys = ax.stackplot(bx, med, colors=colors, linewidth=1.2,
                         edgecolor="black")
    for poly, h in zip(polys, hatches):
        poly.set_hatch(h)
    ax.set_xscale("log")
    ax.set_ylim(0, 100)
    ax.set_xticks([1.5, 3, 10])
    ax.set_xticklabels(["1.5", "3", "10"])
    ax.set_xlim(bx[0], 10)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Tiles per qubit", labelpad=1.5)
    ax.set_ylabel("Error budget [%]")
    fig.legend(handles=[Patch(facecolor=c, hatch=h, edgecolor="black",
                              linewidth=1.0, label=disp(n))
                        for n, c, h in zip(comps, colors, hatches)],
               frameon=False, fontsize=6, ncol=5,
               loc="outside lower center", columnspacing=0.7,
               handlelength=1.1, handletextpad=0.4)
    save(fig, "error-budget")





















def eval_hiding_dynamism(invs):
    """What the schedule absorbs and what the dynamism costs, against
    layout headroom. (a) Executed makespan over the circuit's dependency
    floor -- the ASAP critical path at CNOT = T = S = 1 logical
    steps (the teleported CNOT's chain-advance cost, matching
    src/eval.rs) with frame-tracked H free. A value near 1 means
    reconfigurations, Bell preparations, and cultivations added no
    makespan; below 1, teleported CNOTs complete faster than the floor
    prices them. (b) The auxiliary work running concurrently with that
    schedule: the share of CNOTs served by teleportation and the average
    number of magic states cultivating at once (cultivation tile-timesteps
    over schedule timesteps). (c) Reshapes issued
    per CNOT and (d) the share of occupied space-time spent moving
    patches: the cost of dynamism decays to zero as the regime relaxes."""
    # Feasible operating points only: each (circuit, selector) program now
    # carries one row per distance with distinct overhead (d-aware cultivation
    # occupancy), and the infeasible low-d rows would otherwise dominate the
    # dedup. Convention matches the ledger (FEAS = p_success > 1/e).
    seen = set()
    xs, over, tele, cult, resh, motion = [], [], [], [], [], []
    for r in load_rows("rushhour", "base"):
        key = (r["circuit"], r["selector"])
        if key in seen or r["circuit"] not in invs:
            continue
        if float(r["p_success"]) <= FEAS:
            continue
        seen.add(key)
        xs.append(headroom(r, invs))
        over.append(float(r["overhead"]))
        cn = int(r["n_cnot"]) + int(r["n_tele_cnot"])
        tele.append(100.0 * int(r["n_tele_cnot"]) / cn if cn else np.nan)
        # Cultivation tile-timesteps over schedule timesteps: the average
        # number of magic states cultivating at once.
        ts = float(r["timesteps"])
        cult.append(float(r["cult_blocks"]) / ts if ts else np.nan)
        resh.append(float(r["n_reconfigure"]) / max(
            float(r["n_cnot"]) + float(r["n_tele_cnot"]) + float(r["magic_count"]), 1.0))
        motion.append(100.0 * float(r["motion_blocks"])
                      / max(float(r["active_volume"]), 1.0))
    xs = np.array(xs)

    def binned(ys):
        ys = np.array(ys)
        # Seven edges: coarse enough that the sparse far-spread tail (few
        # points, small-circuit-dominated) shares a bin with the bulk instead
        # of printing a composition dip of its own.
        bins = np.geomspace(max(xs.min(), 0.9), min(xs.max(), 10.0), 7)
        bx, md, q1, q3, hi95 = [], [], [], [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = (xs >= lo) & (xs < hi) & ~np.isnan(ys)
            if sel.sum() >= 8:
                bx.append(math.sqrt(lo * hi))
                md.append(np.median(ys[sel]))
                q1.append(np.percentile(ys[sel], 25))
                q3.append(np.percentile(ys[sel], 75))
                hi95.append(np.percentile(ys[sel], 95))
        return bx, md, q1, q3, hi95

    fig, (ax_o, ax_w) = plt.subplots(
        1, 2, figsize=figsize("single-column", scale_h=0.5),
        sharex=True)

    bx, md, q1, q3, _ = binned(over)
    ax_o.fill_between(bx, q1, q3, color="#0077BB", alpha=0.2, linewidth=0,
                      label="quartiles")
    ax_o.plot(bx, md, color="#0077BB", marker="o", markersize=2.8,
              linewidth=1.6, label="median")
    ax_o.axhline(1.0, color="gray", linestyle=":", linewidth=0.8, zorder=0)
    ax_o.set_ylabel("(a) makespan /\ndependency floor")
    ax_o.yaxis.set_major_formatter(times_formatter())
    ax_o.set_ylim(bottom=0)
    ax_o.legend(frameon=False, fontsize=5.5, loc="upper right")

    bx, md, q1, q3, _ = binned(tele)
    ax_w.fill_between(bx, q1, q3, color="#0077BB", alpha=0.2, linewidth=0)
    ax_w.plot(bx, md, color="#0077BB", marker="o", markersize=2.8, linewidth=1.6)
    ax_w.set_ylabel("(b) teleported\nCNOTs [%]", color="#0077BB")
    ax_w.tick_params(axis="y", labelcolor="#0077BB")
    ax_w.set_ylim(0, 102)
    ax_c = ax_w.twinx()
    bx, md, q1, q3, _ = binned(cult)
    ax_c.fill_between(bx, q1, q3, color="#DDAA33", alpha=0.2, linewidth=0)
    ax_c.plot(bx, md, color="#DDAA33", marker="o", markersize=2.8, linewidth=1.6)
    ax_c.set_ylabel("concurrent\ncultivations", fontsize=6.5, color="#997A24")
    ax_c.tick_params(axis="y", labelcolor="#997A24")
    ax_c.set_ylim(bottom=0)
    ax_c.spines["top"].set_visible(False)
    print("caption-stat concurrent cultivations:",
          [(round(x, 2), round(m, 2)) for x, m in zip(*binned(cult)[:2])])

    for ax in (ax_o, ax_w):
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 10])
        ax.set_xticklabels(["1", "3", "10"], fontsize=6.5)
        ax.xaxis.set_minor_formatter(NullFormatter())
    fig.supxlabel("Tiles per qubit", fontsize=8)
    save(fig, "hiding-dynamism")


# Layout-headroom regimes of the cost-of-dynamism table, in tiles per qubit.
DYNAMISM_BINS = ((0.0, 2.0), (2.0, 5.0), (5.0, math.inf))


def dynamism_totals():
    """Cost-of-dynamism accumulators: per layout-headroom regime, the
    reshapes, ancilla-served gates (CNOTs, teleported CNOTs, and magic
    merges), patch rotations, Hadamards, motion blocks, and occupied
    space-time of every feasible program of the sweep, one program per
    (circuit, layout)."""
    import re

    manifest = open(os.path.join(SUITE_DIR, "paper.toml")).read()
    paths = dict(re.findall(r'name = "([^"]+)"\s*\npath = "([^"]+)"', manifest))
    h_of = {}
    for name, p in paths.items():
        fp = p if os.path.isabs(p) else os.path.join(DATA, "..", p)
        if not os.path.exists(fp):
            fp = os.path.join(SUITE_DIR, "circuits",
                              os.path.basename(p))
        h_of[name] = len(re.findall(r"^h ", open(fp).read(), re.M))

    bins = DYNAMISM_BINS
    acc = {b: defaultdict(float) for b in bins}
    seen = set()
    for r in load_rows("rushhour", "base"):
        key = (r["circuit"], r["selector"])
        if key in seen or float(r["p_success"]) <= FEAS:
            continue
        seen.add(key)
        dn, dm = r["selector"].split(":")[0].split("x")
        hr = int(dn) * int(dm) / int(r["circuit_qubits"])
        for b in bins:
            if b[0] <= hr < b[1]:
                a = acc[b]
                a["resh"] += int(r["n_reconfigure"])
                a["gates"] += (int(r["n_cnot"]) + int(r["n_tele_cnot"])
                               + int(r["magic_count"]))
                a["rot"] += int(r["n_rotate"])
                a["h"] += h_of.get(r["circuit"], 0)
                a["motion"] += float(r["motion_blocks"])
                a["active"] += float(r["active_volume"])
                break
    return acc


def write_dynamism_table():
    """Cost-of-dynamism LaTeX summary: the vanishing per-regime scalars that
    used to be figure panels — reshapes, rotations, and patch motion — pooled
    over the feasible programs of each layout-headroom regime."""
    bins = DYNAMISM_BINS
    acc = dynamism_totals()

    def per(nom, den):
        if nom == 0:
            return "$0$"
        r = den / nom
        return f"1/{r / 1000:.0f}k" if r >= 2000 else f"1/{r:,.0f}"

    def pct(a):
        if not a["motion"]:
            return "$0$"
        v = 100 * a["motion"] / a["active"]
        return f"${v:.2f}\\%$" if v >= 0.01 else "$<0.01\\%$"

    cells = {b: (per(a["resh"], a["gates"]), per(a["rot"], a["h"]), pct(a))
             for b, a in acc.items()}
    lines = [r"\begin{tabularx}{\columnwidth}"
             r"{l*{3}{>{\centering\arraybackslash}X}}", r"\toprule",
             r"tiles per qubit & $<2$ & $2$--$5$ & $\geq 5$ \\",
             r"\midrule"]
    for i, label in enumerate((r"reshapes per anc.-served gate",
                               r"rotations per Hadamard",
                               r"patch motion [\% space-time]")):
        lines.append(label + " & " +
                     " & ".join(cells[b][i] for b in bins) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    out = os.environ.get("FIG_DIR", "figures")
    with open(os.path.join(out, "dynamism-table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("dynamism table:", {str(b): dict(a) for b, a in acc.items()})


def rushhour_fronts(arm):
    """(phys, T_success) frontiers per circuit from one rushhour sweep CSV."""
    pts = defaultdict(list)
    for r in load_rows("rushhour", arm):
        if float(r["p_success"]) > FEAS:
            pts[r["circuit"]].append((int(r["phys"]), float(r["t_success_s"])))
    return {c: pareto(p) for c, p in pts.items()}



def policy_ratios(rh_fronts):
    """Per removed policy, the raw ratios to the full compiler behind the
    ablation table: ``time`` is one matched-qubit T_success ratio per
    benchmark, ``reshape`` one ratio per program the full compiler also
    compiles. The placement entry has no reshape arm -- its members issue
    the same reshapes, they place differently."""
    def time_ratios(arm):
        fronts = rushhour_fronts(arm)
        vals = [matched_ratio(fronts[c], rh_fronts[c])
                for c in sorted(fronts) if c in rh_fronts]
        return [v for v in vals if v is not None]

    def reshape_ratios(arm):
        # Reshape counts vary per occupancy class, so ratios pair the same
        # (circuit, selector, d) program in both sweeps, restricted to rows
        # feasible under the full compiler.
        cur = {(r["circuit"], r["selector"], r["d"]): int(r["n_reconfigure"])
               for r in load_rows("rushhour", "base")
               if float(r["p_success"]) > FEAS}
        abl = {(r["circuit"], r["selector"], r["d"]): int(r["n_reconfigure"])
               for r in load_rows("rushhour", arm)}
        return [abl[k] / cur[k] for k in abl if cur.get(k, 0) > 0]

    def placement_ratios():
        # Committing to a single placement strategy: per circuit, the worst
        # member's matched-T ratio against the pooled three-strategy front.
        pts = {}
        for r in load_rows("rushhour", "base"):
            if float(r["p_success"]) > FEAS:
                tag = r["selector"].split(":")[-1]
                pts.setdefault(r["circuit"], []).append(
                    (int(r["phys"]), float(r["t_success_s"]), tag))
        from plot_paper_pareto import pareto
        out = []
        for c, ps in pts.items():
            if c not in rh_fronts:
                continue
            worst = max(
                matched_ratio(pareto([(p, t) for p, t, g in ps if g == s]),
                              rh_fronts[c]) or 1.0
                for s in ("spread", "even", "density"))
            out.append(worst)
        return out

    return {
        "teleportation": {"time": time_ratios("no_teleport"),
                          "reshape": reshape_ratios("no_teleport")},
        "lookahead selection": {
            "time": time_ratios("no_lookahead"),
            "reshape": reshape_ratios("no_lookahead")},
        "placement portfolio": {"time": placement_ratios()},
    }


def write_policies_table(rh_fronts):
    """Compiler-policy ablation LaTeX summary: each policy removed from the
    otherwise identical compiler, reported as the median (and worst-case)
    ratio to the full compiler in T_success at matched physical qubits and
    in reshapes issued per program."""
    def fmt(vals):
        mx = max(vals)
        mx_s = f"{mx:.0f}" if mx >= 10 else f"{mx:.1f}"
        return (_sev_cell(mx, vmax=100.0)
                + f"${np.median(vals):.2f}\\times$ (${mx_s}\\times$)")

    ratios = policy_ratios(rh_fronts)
    rows = [(name, fmt(v["time"]),
             fmt(v["reshape"]) if "reshape" in v else "--")
            for name, v in ratios.items()]
    lines = [r"\begin{tabularx}{\columnwidth}"
             r"{l*{2}{>{\centering\arraybackslash}X}}", r"\toprule",
             r"removed policy & $T_{\mathrm{succ}}$ vs.\ full & "
             r"reshapes vs.\ full \\",
             r"\midrule"]
    for name, t, rr in rows:
        lines.append(f"{name} & {t} & {rr} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    out = os.environ.get("FIG_DIR", "figures")
    with open(os.path.join(out, "policies-table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def load_cxt():
    """RushHour frontiers when compiled on the CX+T circuit set (DASCOT's
    native input), for the matched-input DASCOT comparison. Falls back to the
    Clifford+T fronts if the sweep is absent."""
    sweep = load_rows("rushhour", "cxt")
    if not sweep:
        return None
    pts = defaultdict(list)
    for r in sweep:
        if float(r["p_success"]) > FEAS:
            pts[r["circuit"]].append((int(r["phys"]), float(r["t_success_s"])))
    return {c: pareto(p) for c, p in pts.items()}


def main():
    invs, rh_fronts = load()
    rh_cxt = load_cxt() or rh_fronts
    write_benchmark_table(invs)
    base = baseline_fronts(invs)

    motivation_frozen(invs)
    eval_advantage(invs, rh_fronts, base)
    write_summary_table(invs, rh_fronts, base, rh_cxt)
    write_sensitivity_table(invs)
    eval_error_budget(invs, rh_fronts)
    eval_cost_overview(invs, rh_fronts)
    eval_compile_cdf(invs, rh_fronts)
    has_mix = "n_tele_cnot" in load_rows("rushhour", "base")[0]
    if has_mix:
        eval_hiding_dynamism(invs)
        write_dynamism_table()
    else:
        print("SKIPPED hiding-dynamism: sweep lacks realization columns")
    ready = all(load_rows("rushhour", arm)
                for arm in ("no_teleport", "no_lookahead"))
    if ready:
        write_policies_table(rh_fronts)
    else:
        print("SKIPPED policies table: ablation sweeps missing")


if __name__ == "__main__":
    main()
