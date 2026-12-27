"""Every quantitative claim of the paper, as LaTeX macros, plus a checker.

Two modes:

  (default)  Recompute each number from the committed CSVs in
             ``benchmarks/data/`` and write ``$FIG_DIR/numbers.tex`` (default
             ``figures/``): one ``\\newcommand`` per value, each preceded by a
             comment naming the exact convention behind it and the unrounded
             value. Macro bodies carry the number as the paper prints it, so
             ``\\input``-ing the file and using the macros reproduces the prose
             verbatim.

  --check    Read the paper's live ``.tex`` sources, pull every numeric literal
             out of the prose (comment lines and comment tails excluded), and
             compare the literals that carry a claim against the recomputed
             values. Prints one row per macro -- computed value, the value(s)
             the prose actually prints, and PASS/MISMATCH/ABSENT -- followed by
             the prose numbers no macro covers. Exits non-zero on any MISMATCH.

Every value reuses the pricing pipeline of ``plot_paper_pareto`` and the
aggregation helpers of ``plot_paper_eval``, and the arms that live outside
the figure set are re-derived by calling their own scripts
(``plot_motivation`` for the static space--time menu,
``analysis/no_pbc_replay`` for the PureMagic replay,
``experiments/epsilon_grant`` and ``experiments/taco_fairness`` for the
fairness arms); nothing here re-derives a cost model.

Macro names spell each system out in camel case: liblsqecc, Lsqca, Othreels
(O3LS), Puremagic, Litinski, Dascot, Taco, Rushhour.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import plot_paper_eval as E
import plot_paper_pareto as P
from paper_plotting import gmean

BASELINES = ("TACO", "DASCOT", "Litinski", "O3LS", "LSQCA", "PureMagic",
             "liblsqecc")

# Summary-table order: the six Clifford+T designs plus DASCOT, which is
# measured against the CX+T sweep.
SUMMARY_SYSTEMS = ("liblsqecc", "LSQCA", "O3LS", "PureMagic", "Litinski",
                   "DASCOT", "TACO")

MACRO_SYSTEM = {
    "liblsqecc": "Liblsqecc", "LSQCA": "Lsqca", "O3LS": "Othreels",
    "PureMagic": "Puremagic", "Litinski": "Litinski", "DASCOT": "Dascot",
    "TACO": "Taco", "RushHour": "Rushhour",
}


# ── numbers ──────────────────────────────────────────────────────────────

@dataclass
class Number:
    """One emitted value.

    ``value`` is the macro body: the number rounded the way the paper prints
    it. ``patterns`` are (regex, group) probes into the paper's prose; each
    match's captured group must equal ``paper`` (defaulting to ``value``).
    An entry with no probe is emitted but not checked.
    """

    name: str
    convention: str
    value: str
    raw: float | None = None
    patterns: tuple = ()
    paper: str | None = None

    @property
    def expected(self) -> str:
        return self.value if self.paper is None else self.paper

    @property
    def body(self) -> str:
        """What the macro expands to. Normally the computed value; where the
        paper deliberately prints a rounder form (``over 3x`` for 3.2), that
        coarser form, so expanding the macro reproduces the page. A ``paper``
        override that only strips digit-group markup is not a coarsening."""
        if self.paper is None or _normalize(self.value) == self.paper:
            return self.value
        return self.paper


def _round(v, digits: int) -> str:
    """Half-up decimal rounding -- the way a number is written by hand;
    Python's default banker's rounding would print 1.25 as 1.2."""
    q = Decimal(1).scaleb(-digits)
    return str(Decimal(repr(float(v))).quantize(q, rounding=ROUND_HALF_UP))


class Ledger:
    def __init__(self):
        self.items: list[Number | str] = []

    def section(self, title: str) -> None:
        self.items.append(title)

    def add(self, name, convention, raw, digits, patterns=(), paper=None):
        self.items.append(Number(name, convention, _round(raw, digits),
                                 float(raw), tuple(patterns), paper))

    def add_literal(self, name, convention, value, patterns=(), paper=None):
        self.items.append(Number(name, convention, str(value), None,
                                 tuple(patterns), paper))

    @property
    def numbers(self):
        return [i for i in self.items if isinstance(i, Number)]


# ── shared derivations ───────────────────────────────────────────────────

def _best_at(front, budget, key):
    vals = [key(p, t) for p, t in front if p <= budget]
    return min(vals) if vals else None


def _matched_medians(invs, base, rh, rh_cxt):
    """Summary-table columns per baseline: minimum feasible chip, T_success
    at matched qubits, physical qubits at the baseline's fastest point under
    matched time, logical volume, and qubit-seconds -- each the median over
    the circuits the baseline compiles, as a ratio to RushHour. DASCOT is
    measured against the CX+T sweep everywhere except qubit-seconds, which
    the summary table prices on the Clifford+T sweep for every system."""
    base_vol = E.load_baseline_volumes(invs)
    rh_vol = {}
    for r in E.load_rows("rushhour", "base"):
        if float(r["p_success"]) <= P.FEAS:
            continue
        v = int(r["bbox_patches"]) * float(r["timespan"])
        c = r["circuit"]
        if c not in rh_vol or v < rh_vol[c]:
            rh_vol[c] = v

    out = {}
    for name in SUMMARY_SYSTEMS:
        rf = rh_cxt if name == "DASCOT" else rh
        fronts = base.get(name, {})
        chip = [fronts[c][0][0] / rf[c][0][0] for c in fronts if c in rf]
        mt = [E.matched_ratio(f, rf[c]) for c, f in fronts.items() if c in rf]
        mt = [v for v in mt if v is not None]
        qm = []
        for c, f in fronts.items():
            if c not in rf:
                continue
            p_b, t_b = f[-1]
            cover = [p for p, t in rf[c] if t <= t_b]
            if cover:
                qm.append(p_b / min(cover))
        lg = [base_vol[name][c] / rh_vol[c]
              for c in base_vol.get(name, {}) if c in rh_vol]
        qs = [min(p * t for p, t in f) / min(p * t for p, t in rh[c])
              for c, f in fronts.items() if c in rh]
        out[name] = {
            "chip": float(np.median(chip)), "matched": float(np.median(mt)),
            "qubits": float(np.median(qm)), "volume": float(np.median(lg)),
            "qubit_seconds": float(np.median(qs)),
        }
    return out


def _bound_factors(invs):
    """Per system, the suite geomean of footprint over the FLASQ bound's and
    of T_success over the bound's, both taken at the system's own
    least-qubit-seconds operating point per circuit, plus the per-circuit
    qubit-seconds gaps those factors multiply to."""
    bound, sysd = E._bound_decomposition(invs)
    out = {}
    for name, d in sysd.items():
        pairs = [(p / bound[c][0], t / bound[c][1])
                 for c, (p, t, _) in d.items() if c in bound]
        if not pairs:
            continue
        out[name] = {
            "space": gmean([x for x, _ in pairs]),
            "time": gmean([y for _, y in pairs]),
            "gaps": [x * y for x, y in pairs],
        }
    return out


def _headroom_series():
    """One row per feasible (circuit, layout) program of the RushHour sweep:
    tiles per qubit, makespan over the dependency floor, teleported-CNOT
    share, and concurrent cultivations -- the hiding-dynamism figure's
    series, deduplicated the same way."""
    invs, _ = P.load()
    seen = set()
    hr, over, tele, cult = [], [], [], []
    for r in E.load_rows("rushhour", "base"):
        key = (r["circuit"], r["selector"])
        if key in seen or r["circuit"] not in invs:
            continue
        if float(r["p_success"]) <= P.FEAS:
            continue
        seen.add(key)
        hr.append(E.headroom(r, invs))
        over.append(float(r["overhead"]))
        cn = int(r["n_cnot"]) + int(r["n_tele_cnot"])
        tele.append(100.0 * int(r["n_tele_cnot"]) / cn if cn else np.nan)
        ts = float(r["timesteps"])
        cult.append(float(r["cult_blocks"]) / ts if ts else np.nan)
    return (np.array(hr), np.array(over), np.array(tele), np.array(cult))


def _binned_medians(xs, ys, nbins=7, min_n=8):
    """The hiding-dynamism figure's binning: geometric bins over tiles per
    qubit, one median per bin holding at least ``min_n`` programs."""
    bins = np.geomspace(max(xs.min(), 0.9), min(xs.max(), 10.0), nbins)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (xs >= lo) & (xs < hi) & ~np.isnan(ys)
        if sel.sum() >= min_n:
            out.append((math.sqrt(lo * hi), float(np.median(ys[sel]))))
    return out


def _static_pooled_tight(design: str) -> float:
    """The pooled counterpart of the RushHour tight-band figure: every
    configuration of ``design`` packed below two tiles per qubit, its
    makespan over the same merge-weighted dependency floor, median over all
    such configurations. Pooling (rather than taking each circuit's best)
    matches how the RushHour side of the same sentence is measured."""
    invs, _ = P.load()
    floor = {c: invs[c][3] for c in invs}
    ratios = []
    if design == "LSQCA":
        for r in E.load_rows("lsqca"):
            c = r["circuit"]
            if c in floor and float(r["space"]) / float(r["n_qubits"]) < 2.0:
                ratios.append(float(r["timesteps"]) / floor[c])
    else:
        raise SystemExit(f"no pooled tight-band reader for {design}")
    return float(np.median(ratios))


def _static_serialization():
    """Each static design's makespan over the same dependency floor RushHour
    is measured against (the circuit's merge-weighted critical path from
    ``invariants.csv``), as the median over the suite of its shortest
    schedule. Every design is read in the logical timesteps its own artifact
    reports, so the comparison is like-for-like with RushHour's ``overhead``
    column. Returned with each design's median tiles per qubit at its
    least-qubit-seconds operating point, which identifies the tightest one."""
    invs, _ = P.load()
    floor = {c: invs[c][3] for c in invs}
    steps = defaultdict(lambda: defaultdict(list))
    for r in E.load_rows("lsqca"):
        steps["LSQCA"][r["circuit"]].append(float(r["timesteps"]))
    for r in E.load_rows("o3ls"):
        steps["O3LS"][r["circuit"]].append(float(r["time_steps"]))
    for r in E.load_rows("litinski"):
        steps["Litinski"][r["circuit"]].append(float(r["time_steps"]))
    for c, designs in P.load_liblsqecc().items():
        for _tiles, st, _m, _occ, _q in designs:
            steps["liblsqecc"][c].append(st)
    for r in E.load_rows("puremagic", P.PUREMAGIC_PUBLISHED_ARMS):
        if r["mode"] == "puremagic":
            steps["PureMagic"][r["circuit"]].append(float(r["timesteps"]))
    for c, per_dk in P.load_taco().items():
        for (d, _k, _p), value in per_dk.items():
            steps["TACO"][c].append(value[0] / d)

    _, sysd = E._bound_decomposition(invs)
    out = {}
    for name, per_c in steps.items():
        ratios = [min(v) / floor[c] for c, v in per_c.items()
                  if c in floor and floor[c] > 0]
        density = [tiles / invs[c][0]
                   for c, (_p, _t, tiles) in sysd.get(name, {}).items()]
        out[name] = (float(np.median(ratios)),
                     float(np.median(density)) if density else float("inf"))
    return out


def _pbc_leads(base, rh):
    """Per baseline, the factors by which it finishes ahead of RushHour at
    matched qubits: one per benchmark where ``E.matched_ratio`` lands below
    one, inverted so the factor reads as the baseline's lead. Benchmarks
    where RushHour leads contribute nothing, so the list length is the
    number of benchmarks the design leads on and its maximum is the "up to"
    factor."""
    out = {}
    for name, fronts in base.items():
        leads = []
        for c, f in fronts.items():
            if c not in rh:
                continue
            r = E.matched_ratio(f, rh[c])
            if r is not None and r < 1.0:
                leads.append(1.0 / r)
        out[name] = sorted(leads, reverse=True)
    return out


def _puremagic_floor_ratios(invs):
    """PureMagic's omega=1 PPM-transpiled program depth (``ppm_depth``) over
    the circuit's merge-weighted dependency floor (``l_merge``), one ratio
    per benchmark -- the floor arm of ``analysis/no_pbc_replay.py``. Below
    one means Clifford absorption has compressed the reaction-relevant chain
    below what the circuit model can express."""
    floor = {c: invs[c][3] for c in invs}
    return [float(r["ppm_depth"]) / floor[r["circuit"]]
            for r in E.load_rows("puremagic", "w1")
            if r["omega"] == "1" and r["circuit"] in floor]


def _no_pbc_matched(rh):
    """The no-PBC replay against RushHour: PureMagic's own scheduler run on
    identity-frame programs (one PPM item per gate, no Clifford absorption),
    priced through its shipped front conventions and compared at matched
    qubits, one ratio per benchmark. Re-derived through
    ``analysis/no_pbc_replay.noabs_fronts`` from the committed replay
    medians where its dependencies import, and read back from the
    ``data/rushhour_no_pbc.csv`` that script writes otherwise."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    cwd = os.getcwd()
    try:
        sys.path.insert(0, root)
        from benchmarks.analysis.no_pbc_replay import noabs_fronts
        fronts = noabs_fronts()
        vals = [E.matched_ratio(fronts[c], rh[c])
                for c in sorted(rh) if c in fronts]
        vals = [v for v in vals if v is not None]
        if not vals:
            raise ValueError("no replayed programs")
    except Exception:
        path = os.path.join(P.DATA, "rushhour_no_pbc.csv")
        vals = [float(r["matched_tsucc_ratio"])
                for r in csv.DictReader(open(path))]
    finally:
        os.chdir(cwd)
    return vals


def _menu_geometries(invs):
    """Every published design's configurations as (tiles, logical
    timesteps) per benchmark, read through the pricing module's own
    geometry loaders: the candidate set ``E._bound_decomposition`` prices,
    before pricing picks one point out of it. Each design's timesteps are
    the ones its own artifact reports, so schedule lengths compare
    like-for-like across designs."""
    geom = defaultdict(lambda: defaultdict(list))
    for name, loader in (("LSQCA", P.load_lsqca), ("O3LS", P.load_o3ls),
                         ("liblsqecc", P.load_liblsqecc),
                         ("PureMagic", P.load_puremagic)):
        for c, designs in loader().items():
            if c in invs:
                for g in designs:
                    geom[name][c].append((float(g[0]), float(g[1])))
    for c, blocks in E._litinski_blocks().items():
        if c in invs:
            for tiles, steps, _m in blocks:
                geom["Litinski"][c].append((float(tiles), float(steps)))
    for c, per_dk in P.load_taco().items():
        if c not in invs:
            continue
        for (d, k, _p), value in per_dk.items():
            n_reg, factory = value[3], value[5]
            ports = (3 * math.ceil((k - 2) / 2)
                     if factory < 0 and k > 2 else 0)
            geom["TACO"][c].append(
                (1.5 * n_reg + 4 * k + ports + max(factory, 0),
                 value[0] / d))
    return geom


def _ceil(v, digits: int) -> str:
    """The smallest number with ``digits`` decimals that is not below ``v``:
    how prose states a measured maximum as a bound ("stays below 5%")."""
    q = Decimal(1).scaleb(-digits)
    return str(Decimal(repr(float(v))).quantize(q, rounding=ROUND_CEILING))


def _epsilon_grant():
    """The granted-feasibility sensitivity arm of
    ``experiments/epsilon_grant.py``: the best baseline's T_success over
    RushHour's once every baseline keeps its operating points past the
    feasibility cutoff, over the grid cells where RushHour is otherwise the
    only feasible system."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    sys.path.insert(0, root)
    from benchmarks.experiments.epsilon_grant import measure
    return measure()


def _taco_fairness_weakest():
    """The weakest of the TACO matched-pricing sensitivity arms: the smallest
    per-arm median T_success ratio at matched qubits, over the seven arms of
    ``experiments/taco_fairness.py``. Re-derived through that script's own
    summarize path from the raw sweep where its dependencies import, and read
    back from the summary CSV it ships otherwise."""
    import contextlib
    import tempfile
    from pathlib import Path

    root = Path(os.path.dirname(os.path.abspath(__file__))).parent
    raw = root / "data" / "taco_fairness_sensitivity.csv"
    summary = root / "data" / "taco_fairness_summary.csv"
    fig_dir = os.environ.get("FIG_DIR")
    try:
        sys.path.insert(0, str(root.parent))
        from benchmarks.experiments.taco_fairness import summarize
        with tempfile.TemporaryDirectory() as tmp:
            summary = Path(tmp) / "summary.csv"
            with open(os.devnull, "w") as null:
                with contextlib.redirect_stdout(null):
                    # summarize also draws its sensitivity figure, and points
                    # FIG_DIR at the directory it was handed to do so
                    summarize(raw, summary, Path(tmp))
            rows = list(csv.DictReader(open(summary)))
    except Exception:
        rows = list(csv.DictReader(open(summary)))
    finally:
        os.environ.pop("FIG_DIR", None)
        if fig_dir is not None:
            os.environ["FIG_DIR"] = fig_dir
    return min(float(r["median_ratio"]) for r in rows)


# ── the ledger ───────────────────────────────────────────────────────────

def compute() -> Ledger:
    invs, rh = P.load()
    rh_cxt = E.load_cxt() or rh
    base = E.baseline_fronts(invs)
    bound_min = {c: P.floor_front(invs[c], False)[0][0] for c in invs}
    n_suite = len(invs)

    L = Ledger()

    # ---- suite ----------------------------------------------------------
    L.section("Suite")
    L.add_literal(
        "numBenchmarks",
        "circuits in the evaluated suite (invariants.csv rows)",
        n_suite,
        patterns=[(r"(\d+) representative(?: Clifford)", 1),
                  (r"(\d+) representative benchmarks", 1),
                  (r"of (?:the )?\$(\d+)\$ (?:benchmarks|circuits)", 1)])
    qubits = [invs[c][0] for c in invs]
    L.add_literal(
        "numSuiteQubitsLo",
        "smallest benchmark, in logical qubits",
        min(qubits), patterns=[(r"at (\d+)--\d+ qubits", 1)])
    L.add_literal(
        "numSuiteQubitsHi",
        "largest benchmark, in logical qubits",
        max(qubits), patterns=[(r"at \d+--(\d+) qubits", 1)])
    t_max = max(invs[c][1] for c in invs)
    L.add_literal(
        "numSuiteTGatesMaxK",
        "T gates of the heaviest benchmark, in thousands, as the prose "
        f"prints it [{t_max:.6g}]",
        int(t_max // 1000),
        patterns=[(r"up to \$(\d+)\$k \$T\$ gates", 1)])
    L.add_literal(
        "numDascotCoverage",
        "benchmarks DASCOT compiles within its one-hour budget "
        "(circuits with a feasible point in dascot.csv)",
        len(base.get("DASCOT", {})),
        patterns=[(r"compiles only \$(\d+)\$ of the \$35\$ circuits", 1),
                  (r"compiles \$(\d+)\$ of \$35\$ benchmarks", 1)])

    # ---- the static space-time menu -------------------------------------
    L.section("The static space--time menu")
    menu = _menu_geometries(invs)
    lean = {n: float(np.median([min(t for t, _ in v) / invs[c][0]
                                for c, v in per.items()]))
            for n, per in menu.items()}
    serial = {n: float(np.median([min(x for _, x in v) / invs[c][3]
                                  for c, v in per.items()]))
              for n, per in menu.items()}
    densest = min(lean, key=lambda n: lean[n])
    fastest = min(serial, key=lambda n: serial[n])
    L.add("numMenuDensestTiles",
          f"the densest published design ({densest}): the tiles per qubit "
          "of its leanest configuration, median over the suite",
          lean[densest], 1,
          patterns=[(r"densest approach uses \$([\d.]+)\$ tiles per qubit",
                     1)])
    L.add("numMenuFastestTiles",
          f"the fastest published design ({fastest}, the shortest schedule "
          "over the dependency floor): same convention, tiles per qubit of "
          "its leanest configuration",
          lean[fastest], 1)
    L.add("numMenuFastestSpaceMultiple",
          "the fastest design's leanest configuration over the densest "
          "design's, in tiles per qubit; the prose states it as a lower "
          "bound",
          lean[fastest] / lean[densest], 1,
          patterns=[(r"requires over \$(\d+)\\times\$ the space", 1)],
          paper=_round(math.floor(lean[fastest] / lean[densest]), 0))

    # How much slower the densest design is than the fastest one has no
    # single convention: each of these prices the same pair of designs on a
    # different basis, and the prose has to name the one it means.
    pair = [c for c in menu[densest] if c in menu[fastest]]
    # The exchange-rate figure lists Litinski's three architectures
    # separately; a design that ships several is taken at its shortest one.
    canon = {}
    for name, (_tiles, steps) in P.exchange_rates().items():
        design = name.split("/")[0]
        if design not in canon or steps < canon[design]:
            canon[design] = steps
    if densest in canon and fastest in canon:
        L.add("numMenuSlowdownCanonical",
              "densest over fastest in logical steps per dependency depth, "
              "each design at its published canonical configuration, suite "
              "geomean (the exchange-rate figure's convention)",
              canon[densest] / canon[fastest], 1)
    L.add("numMenuSlowdownShortest",
          "densest over fastest in the length of each design's shortest "
          "schedule for the benchmark, median over the suite",
          float(np.median([min(x for _, x in menu[densest][c]) /
                           min(x for _, x in menu[fastest][c])
                           for c in pair])), 1)
    L.add("numMenuSlowdownFloorMedians",
          "the two designs' median shortest schedule over the dependency "
          "floor, densest over fastest (a ratio of medians, not a median "
          f"of ratios: {serial[densest]:.2f} over {serial[fastest]:.2f})",
          serial[densest] / serial[fastest], 1)
    _, sysd = E._bound_decomposition(invs)
    best_pair = [c for c in sysd.get(densest, {}) if c in sysd.get(fastest, {})]
    L.add("numMenuSlowdownBestPoint",
          "densest over fastest in T_success at each design's own "
          "least-qubit-seconds operating point, median over the suite",
          float(np.median([sysd[densest][c][1] / sysd[fastest][c][1]
                           for c in best_pair])), 1)
    L.add("numMenuSlowdownFastestPoint",
          "densest over fastest in T_success at each design's fastest "
          "feasible operating point, median over the suite",
          float(np.median([min(t for _, t in base[densest][c]) /
                           min(t for _, t in base[fastest][c])
                           for c in base[densest] if c in base[fastest]])), 1)
    menu_factors = _bound_factors(invs)
    L.add("numMenuSlowdownBoundNormalized",
          "densest over fastest in the suite geomean of T_success over the "
          "FLASQ bound's, each at its least-qubit-seconds point "
          f"({menu_factors[densest]['time']:.2f} over "
          f"{menu_factors[fastest]['time']:.2f})",
          menu_factors[densest]["time"] / menu_factors[fastest]["time"], 1)
    # The prose pairs the two designs AT THE DENSITY EXTREMES it names:
    # the densest design held at its densest configuration (its fastest
    # schedule among the configurations tied at that density) against the
    # fastest design's shortest schedule. Both sides therefore sit at the
    # operating point the sentence describes rather than at each design's
    # own best product.
    qubits = {c: invs[c][0] for c in invs}
    densest_config = []
    for c in pair:
        density = [(tiles / qubits[c], steps) for tiles, steps in menu[densest][c]]
        floor_density = min(d for d, _ in density)
        held = min(s for d, s in density if d <= floor_density * (1 + 1e-9))
        densest_config.append(held / min(s for _, s in menu[fastest][c]))
    L.add("numMenuSlowdownDensestConfig",
          "densest over fastest with the densest design pinned to its "
          "densest configuration (fastest schedule among the ties at that "
          "density) and the fastest design at its shortest schedule, "
          "median over the suite",
          float(np.median(densest_config)), 0,
          patterns=[(r"runs a median \$(\d+)\\times\$ slower", 1)])

    menu_matched = [E.matched_ratio(base[densest][c], base[fastest][c])
                    for c in base[densest] if c in base[fastest]]
    menu_matched = [v for v in menu_matched if v is not None]
    L.add("numMenuSlowdownMatched",
          "densest over fastest at matched qubits, median over the "
          f"benchmarks where the comparison is defined ({len(menu_matched)} "
          "of the suite: the fastest design's frontier rarely reaches down "
          "to the densest design's footprints)",
          float(np.median(menu_matched)), 1)

    # ---- feasibility ----------------------------------------------------
    L.section("Feasibility at the minimum chip")
    sole = [c for c in invs if c in rh
            and not any(base.get(n, {}).get(c)
                        and base[n][c][0][0] <= rh[c][0][0]
                        for n in BASELINES)]
    L.add("numSoleShare",
          "share of benchmarks whose minimum feasible chip for RushHour is "
          "smaller than every baseline's minimum feasible chip, so RushHour "
          "is the only system that runs there",
          100.0 * len(sole) / n_suite, 0,
          patterns=[(r"\$(\d+)\\%\$ of benchmarks run only", 1),
                    (r"\$(\d+)\\%\$ of benchmarks execut", 1)])
    L.add_literal(
        "numSoleCount",
        "count behind numSoleShare: benchmarks that run on no baseline at "
        "RushHour's minimum feasible chip",
        len(sole),
        patterns=[(r"\$(\d+)\$ of \$35\$ benchmarks run on no baseline", 1)])

    def coverage(fronts, k):
        return sum(1 for c in bound_min
                   if fronts.get(c) and fronts[c][0][0] <= k * bound_min[c])

    L.add_literal(
        "numTightChipRushhour",
        "benchmarks RushHour completes at 1.5x each benchmark's physical "
        "minimum (the smallest chip the FLASQ bound itself runs it on)",
        coverage(rh, 1.5),
        patterns=[(r"runs \$(\d+)\$ of \$35\$ circuits", 1)])
    static_15 = {n: coverage(base.get(n, {}), 1.5) for n in BASELINES}
    best_static = max(static_15, key=lambda n: static_15[n])
    L.add_literal(
        "numTightChipStatic",
        f"same budget, best baseline ({best_static})",
        static_15[best_static],
        patterns=[(r"\(LSQCA\) runs \$(\d+)\$", 1)])

    ks = np.geomspace(1.0, 5.0, 2000)

    def suite_budget(fronts):
        for k in ks:
            if coverage(fronts, k) == n_suite:
                return float(k)
        return float("inf")

    L.add("numSuiteBudgetRushhour",
          "chip budget, in multiples of each benchmark's physical minimum, "
          "at which RushHour completes all 35 benchmarks",
          suite_budget(rh), 1,
          patterns=[(r"completes the suite at \$([\d.]+)\\times\$", 1)])
    base_budgets = {n: suite_budget(base.get(n, {})) for n in BASELINES}
    best_budget_sys = min(base_budgets, key=lambda n: base_budgets[n])
    L.add("numSuiteBudgetBaseline",
          f"same, earliest baseline ({best_budget_sys})",
          base_budgets[best_budget_sys], 1,
          patterns=[(r"the best baseline at \$([\d.]+)\\times\$", 1)])

    # ---- minimum-chip ratios -------------------------------------------
    L.section("Minimum feasible chip vs RushHour (per-system medians)")
    med = _matched_medians(invs, base, rh, rh_cxt)
    for name in SUMMARY_SYSTEMS:
        L.add(f"numMinChip{MACRO_SYSTEM[name]}",
              f"{name}: median over the benchmarks it compiles of its "
              "minimum feasible chip over RushHour's"
              + (" (CX+T sweep)" if name == "DASCOT" else ""),
              med[name]["chip"], 2)
    chip_lo = min(SUMMARY_SYSTEMS, key=lambda n: med[n]["chip"])
    chip_hi = max(SUMMARY_SYSTEMS, key=lambda n: med[n]["chip"])
    L.add("numMinChipLo", f"smallest of the per-system medians ({chip_lo})",
          med[chip_lo]["chip"], 1,
          patterns=[(r"\$([\d.]+)\$--\$[\d.]+\\times\$ larger chips?", 1),
                    (r"chip size by \$([\d.]+)\$--\$[\d.]+\\times\$", 1),
                    (r"needs a \$([\d.]+)\\times\$ \(LSQCA\)", 1),
                    (r"median \$([\d.]+)\$--\$[\d.]+\\times\$ smaller "
                     r"minimum feasible chip", 1)])
    L.add("numMinChipHi", f"largest of the per-system medians ({chip_hi})",
          med[chip_hi]["chip"], 1,
          patterns=[(r"\$[\d.]+\$--\$([\d.]+)\\times\$ larger chips?", 1),
                    (r"chip size by \$[\d.]+\$--\$([\d.]+)\\times\$", 1),
                    (r"to \$([\d.]+)\\times\$ \(DASCOT\)", 1),
                    (r"median \$[\d.]+\$--\$([\d.]+)\\times\$ smaller "
                     r"minimum feasible chip", 1)])

    # ---- speed at matched budgets ---------------------------------------
    L.section("Speedup over the best feasible alternative")

    def conditional_speedup(k, key):
        """Per benchmark that both RushHour and at least one baseline
        complete within k x its physical minimum, the best baseline's value
        over RushHour's. Benchmarks with no feasible baseline are dropped,
        not counted as unbounded."""
        out = []
        for c in invs:
            budget = k * bound_min[c]
            rv = _best_at(rh.get(c, []), budget, key)
            if rv is None:
                continue
            bv = [_best_at(base[n][c], budget, key)
                  for n in BASELINES if c in base.get(n, {})]
            bv = [v for v in bv if v is not None]
            if bv:
                out.append(min(bv) / rv)
        return out

    t_key = (lambda p, t: t)
    qs_key = (lambda p, t: p * t)
    sp_tight = conditional_speedup(1.5, t_key)
    sp_wide = conditional_speedup(2.0, t_key)
    L.add("numSpeedupTight",
          "T_success speedup over the best feasible baseline at 1.5x the "
          "physical minimum, median over the benchmarks where any baseline "
          f"is feasible ({len(sp_tight)} of {n_suite})",
          float(np.median(sp_tight)), 1,
          patterns=[(r"median \$([\d.]+)\\times\$ sooner", 1)])
    L.add("numSpeedupBandLo",
          "same convention at the constrained band's upper end (2x the "
          f"physical minimum), median over {len(sp_wide)} benchmarks",
          float(np.median(sp_wide)), 1,
          patterns=[(r"median \$([\d.]+)\$--\$[\d.]+\\times\$ (?:faster|sooner) "
                     r"than the best feasible alternative", 1)])
    L.add("numSpeedupBandHi",
          "same convention at the constrained band's lower end (1.5x)",
          float(np.median(sp_tight)), 1,
          patterns=[(r"median \$[\d.]+\$--\$([\d.]+)\\times\$ (?:faster|sooner) "
                     r"than the best feasible alternative", 1)])

    k = 2.0
    outright = 0
    for c in invs:
        budget = k * bound_min[c]
        vals = [_best_at(base[n].get(c, []), budget, t_key)
                for n in BASELINES if c in base.get(n, {})]
        vals = [v for v in vals if v is not None]
        rv = _best_at(rh.get(c, []), budget, t_key)
        if rv is not None and (not vals or rv <= min(vals)):
            outright += 1
    L.add("numOutrightBestShare",
          "share of benchmarks whose best T_success at 2x the physical "
          f"minimum is RushHour's ({outright} of {n_suite}); ties count for "
          "RushHour",
          100.0 * outright / n_suite, 0,
          patterns=[(r"best result on \$(\d+)\\%\$ of benchmarks", 1)])
    L.add_literal("numOutrightBestCount",
                  "count behind numOutrightBestShare", outright)

    # gap to the best feasible result, the chip-size sweep's convention
    ks_sweep = np.geomspace(1.0, 5.0, 60)
    fronts_of = {"RushHour": rh, **{n: base.get(n, {}) for n in BASELINES}}
    best_all = {}
    for c in invs:
        best_all[c] = []
        for kk in ks_sweep:
            vals = [_best_at(f.get(c, []), kk * bound_min[c], t_key)
                    for f in fronts_of.values()]
            vals = [v for v in vals if v is not None]
            best_all[c].append(min(vals) if vals else None)
    gap_curve = []
    for i, kk in enumerate(ks_sweep):
        regs = []
        for c in invs:
            if best_all[c][i] is None:
                continue
            v = _best_at(rh.get(c, []), kk * bound_min[c], t_key)
            regs.append(v / best_all[c][i] if v is not None else np.inf)
        r = np.sort(regs)
        gap_curve.append(r[int(math.ceil(0.5 * len(r))) - 1] if len(r)
                         else np.inf)
    L.add("numMaxGapToBest",
          "largest value the median gap to the best feasible T_success "
          "reaches over the 1x-5x chip sweep, RushHour's curve (infeasible "
          "benchmarks count as unbounded, so the median is nearest-rank)",
          max(g for g in gap_curve if np.isfinite(g)), 1,
          patterns=[(r"never exceeds \$\{\\sim\}([\d.]+)\\times\$", 1),
                    (r"stays within \$\{\\sim\}([\d.]+)\\times\$ of the best "
                     r"feasible result", 1)])

    # ---- matched-qubit time and matched-time space ----------------------
    L.section("Matched-budget medians vs RushHour (per-system)")
    for name in SUMMARY_SYSTEMS:
        L.add(f"numMatched{MACRO_SYSTEM[name]}",
              f"{name}: median over its frontier points of its T_success "
              "over the best RushHour point at no more physical qubits, "
              "then the median over the benchmarks it compiles"
              + (" (CX+T sweep)" if name == "DASCOT" else ""),
              med[name]["matched"], 2,
              patterns=[(r"PureMagic runs a median \$([\d.]+)\\times\$",
                         1)] if name == "PureMagic" else [],
              paper="0.9" if name == "PureMagic" else None)
    others = [n for n in SUMMARY_SYSTEMS if n != "PureMagic"]
    m_lo = min(others, key=lambda n: med[n]["matched"])
    m_hi = max(others, key=lambda n: med[n]["matched"])
    L.add("numMatchedLo",
          f"smallest per-system matched-qubit median excluding PureMagic "
          f"({m_lo})", med[m_lo]["matched"], 1,
          patterns=[(r"median \$([\d.]+)\$--\$[\d.]+\\times\$ sooner than "
                     r"every design", 1)])
    L.add("numMatchedHi",
          f"largest per-system matched-qubit median excluding PureMagic "
          f"({m_hi})", med[m_hi]["matched"], 1,
          patterns=[(r"median \$[\d.]+\$--\$([\d.]+)\\times\$ sooner than "
                     r"every design", 1)])

    # ---- where a PBC compiler leads --------------------------------------
    L.section("Pauli-based-computation leads at matched qubits")
    leads = _pbc_leads(base, rh)
    lead_probe = {
        "O3LS": [(r"O3LS leads by up to \$([\d.]+)\\times\$", 1)],
        "PureMagic": [(r"PureMagic by up to \$([\d.]+)\\times\$", 1)],
        "Litinski": [(r"blocks by up to \$([\d.]+)\\times\$", 1)],
    }
    count_probe = {
        "PureMagic": [(r"on (\d+) circuits at a large space overhead", 1)],
    }
    for name in ("O3LS", "PureMagic", "Litinski"):
        L.add(f"numPbcLead{MACRO_SYSTEM[name]}",
              f"{name}: the largest factor by which it beats RushHour at "
              "matched qubits on any benchmark (the inverse of its "
              "matched-qubit median where that median is below one)",
              leads[name][0], 1, patterns=lead_probe[name])
        L.add_literal(
            f"numPbcLeadCount{MACRO_SYSTEM[name]}",
            f"{name}: benchmarks it beats RushHour on under that "
            "convention, of the 35 it compiles",
            len(leads[name]), patterns=count_probe.get(name, ()))

    L.section("PureMagic's model boundary")
    floor_ratios = _puremagic_floor_ratios(invs)
    L.add("numPuremagicFloorRatio",
          "PureMagic's omega=1 PPM program depth over the circuit-model "
          "dependency floor (l_merge), median over the suite; below one "
          "because Clifford absorption compresses the chain the circuit "
          "model cannot",
          float(np.median(floor_ratios)), 2,
          patterns=[(r"programs run at \$([\d.]+)\\times\$ the "
                     r"circuit-model dependency floor", 1)])
    no_pbc = _no_pbc_matched(rh)
    L.add("numNoPbcReplay",
          "PureMagic's scheduler replayed on identity-frame programs (no "
          "Clifford absorption) against RushHour at matched qubits, median "
          "over the suite",
          float(np.median(no_pbc)), 1,
          patterns=[(r"schedules lose to \\rush\{\} by a median "
                     r"\$([\d.]+)\\times\$", 1)])
    L.add_literal(
        "numNoPbcReplayWins",
        f"benchmarks where RushHour leads that replay, of {len(no_pbc)}",
        sum(1 for v in no_pbc if v > 1.0))

    L.section("Physical qubits at matched T_success (per-system medians)")
    for name in SUMMARY_SYSTEMS:
        L.add(f"numQubitsMatched{MACRO_SYSTEM[name]}",
              f"{name}: at its fastest frontier point, its physical qubits "
              "over the leanest RushHour point no slower than it, median "
              "over the benchmarks it compiles"
              + (" (CX+T sweep)" if name == "DASCOT" else ""),
              med[name]["qubits"], 2)
    q_lo = min(SUMMARY_SYSTEMS, key=lambda n: med[n]["qubits"])
    q_hi = max(SUMMARY_SYSTEMS, key=lambda n: med[n]["qubits"])
    L.add("numQubitsMatchedLo",
          f"smallest of those medians ({q_lo})", med[q_lo]["qubits"], 1,
          patterns=[(r"needs \$([\d.]+)\$--\$[\d.]+\\times\$", 1)])
    L.add("numQubitsMatchedHi",
          f"largest of those medians ({q_hi})", med[q_hi]["qubits"], 1,
          patterns=[(r"needs \$[\d.]+\$--\$([\d.]+)\\times\$", 1)])

    # ---- qubit-seconds ---------------------------------------------------
    L.section("Qubit-seconds vs RushHour (per-system medians)")
    for name in SUMMARY_SYSTEMS:
        L.add(f"numQubitSeconds{MACRO_SYSTEM[name]}",
              f"{name}: its least qubit-seconds operating point over "
              "RushHour's least, median over the benchmarks it compiles "
              "(Clifford+T sweep for every system)",
              med[name]["qubit_seconds"], 2)
    qs_others = [n for n in SUMMARY_SYSTEMS if n != "PureMagic"]
    qs_lo = min(qs_others, key=lambda n: med[n]["qubit_seconds"])
    qs_hi = max(qs_others, key=lambda n: med[n]["qubit_seconds"])
    L.add("numQubitSecondsLo",
          f"smallest per-system qubit-seconds median excluding PureMagic "
          f"({qs_lo})", med[qs_lo]["qubit_seconds"], 1,
          patterns=[(r"runs \$([\d.]+)\$--\$[\d.]+\\times\$ cheaper", 1)])
    L.add("numQubitSecondsHi",
          f"largest per-system qubit-seconds median excluding PureMagic "
          f"({qs_hi})", med[qs_hi]["qubit_seconds"], 0,
          patterns=[(r"runs \$[\d.]+\$--\$([\d.]+)\\times\$ cheaper", 1)])

    L.section("Logical volume vs RushHour (per-system medians)")
    for name in SUMMARY_SYSTEMS:
        L.add(f"numLogicalVolume{MACRO_SYSTEM[name]}",
              f"{name}: its least logical volume (tiles x rounds) over "
              "RushHour's least, median over the benchmarks it compiles",
              med[name]["volume"], 2)
    v_lo = min(SUMMARY_SYSTEMS, key=lambda n: med[n]["volume"])
    v_next = sorted(SUMMARY_SYSTEMS, key=lambda n: med[n]["volume"])[1]
    L.add("numLogicalVolumeBest",
          f"smallest of those medians ({v_lo})", med[v_lo]["volume"], 1,
          patterns=[(r"nearest at \$([\d.]+)\\times\$", 1)])
    L.add("numLogicalVolumeNext",
          f"second smallest ({v_next})", med[v_next]["volume"], 1,
          patterns=[(r"every other design at \$([\d.]+)\\times\$ or more", 1)])

    # ---- qubit-seconds advantage at 2x ----------------------------------
    L.section("Qubit-seconds advantage on constrained chips")

    def sweep_ratios(k, key):
        """The chip-size sweep's convention: over every benchmark RushHour
        completes within the budget, the best feasible baseline's value over
        RushHour's, a benchmark with no feasible baseline counting as
        unbounded. Percentiles are nearest-rank so the infinities are
        well defined."""
        out = []
        for c, rf in rh.items():
            budget = k * bound_min[c]
            rv = _best_at(rf, budget, key)
            if rv is None:
                continue
            bv = [_best_at(base[n][c], budget, key)
                  for n in BASELINES if c in base.get(n, {})]
            bv = [v for v in bv if v is not None]
            out.append(min(bv) / rv if bv else np.inf)
        return np.sort(out)

    r2 = sweep_ratios(2.0, qs_key)
    med_qs = r2[min(len(r2) - 1, int(math.ceil(0.5 * len(r2))))]
    finite = r2[np.isfinite(r2)]
    L.add("numQubitSecondsAdvantage",
          "qubit-seconds of the best feasible baseline over RushHour's at 2x "
          "the physical minimum, nearest-rank median over the benchmarks "
          "RushHour completes there (no feasible baseline counts as "
          "unbounded)",
          float(med_qs), 1,
          patterns=[(r"median \$([\d.]+)\\times\$ \(up to over", 1)])
    L.add("numQubitSecondsAdvantageMax",
          "largest finite value of the same ratio at that budget",
          float(finite.max()), 1,
          patterns=[(r"up to over \$(\d+)\\times\$", 1)],
          paper=_round(math.floor(finite.max()), 0))

    # ---- distance to the FLASQ bound ------------------------------------
    L.section("Distance to the FLASQ bound")
    factors = _bound_factors(invs)
    for name in ("RushHour",) + SUMMARY_SYSTEMS:
        f = factors.get(name)
        if f is None:
            continue  # DASCOT compiles CX+T inputs, incomparable to the bound
        L.add(f"numBoundGap{MACRO_SYSTEM[name]}",
              f"{name}: suite geomean of qubit-seconds over the FLASQ "
              "bound's, each system at its own least-qubit-seconds point "
              "per benchmark",
              f["space"] * f["time"], 2)
        L.add(f"numBoundSpace{MACRO_SYSTEM[name]}",
              f"{name}: the space half of that gap (footprint over the "
              "bound's, suite geomean)", f["space"], 2,
              patterns=([(r"in space \(\$([\d.]+)\\times\$ against", 1)]
                        if name == "RushHour" else
                        [(r"in space \(\$[\d.]+\\times\$ against "
                          r"\$([\d.]+)\\times\$", 1)]
                        if name == "PureMagic" else []))
        L.add(f"numBoundTime{MACRO_SYSTEM[name]}",
              f"{name}: the time half of that gap (T_success over the "
              "bound's, suite geomean)", f["time"], 2,
              patterns=([(r"in time \(\$[\d.]+\\times\$ against "
                          r"\$([\d.]+)\\times\$", 1)]
                        if name == "RushHour" else
                        [(r"in time \(\$([\d.]+)\\times\$ against", 1)]
                        if name == "PureMagic" else
                        [(r"\$\{\\sim\}(\d+)\\times\$ in time", 1)]
                        if name == "LSQCA" else []),
              paper=_round(f["time"], 0) if name == "LSQCA" else None)

    rh_gaps = factors["RushHour"]["gaps"]
    L.add("numBoundGapGeomean",
          "RushHour's suite geomean qubit-seconds gap to the FLASQ bound",
          gmean(rh_gaps), 1,
          patterns=[(r"geomean per-circuit gap is \$([\d.]+)\\times\$", 1),
                    (r"lies only \$([\d.]+)\\times\$ from the FLASQ bound", 1),
                    (r"running \$([\d.]+)\\times\$ from the FLASQ bound", 1),
                    (r"run \$([\d.]+)\\times\$ from an idealized-machine", 1),
                    (r"operating within \$([\d.]+)\\times\$ of it", 1)])
    L.add("numBoundGapMedian",
          "median of the same per-benchmark gaps",
          float(np.median(rh_gaps)), 1)
    L.add("numBoundGapMax",
          "largest of the same per-benchmark gaps", max(rh_gaps), 1,
          patterns=[(r"never exceeds \$([\d.]+)\\times\$\.", 1)])
    priced = [n for n in factors if n not in ("RushHour", "PureMagic")]
    g_lo = min(priced, key=lambda n: factors[n]["space"] * factors[n]["time"])
    g_hi = max(priced, key=lambda n: factors[n]["space"] * factors[n]["time"])
    L.add("numBoundGapOthersLo",
          f"smallest bound gap among the bound-priced designs other than "
          f"RushHour and PureMagic ({g_lo})",
          factors[g_lo]["space"] * factors[g_lo]["time"], 0,
          patterns=[(r"design is at \$(\d+)\$--\$\d+\\times\$", 1)])
    L.add("numBoundGapOthersHi",
          f"largest of the same ({g_hi})",
          factors[g_hi]["space"] * factors[g_hi]["time"], 0,
          patterns=[(r"design is at \$\d+\$--\$(\d+)\\times\$", 1)])

    # ---- frontier width --------------------------------------------------
    L.section("Frontier width")
    rh_w = [len(f) for f in rh.values()]
    L.add("numFrontierRushhour",
          "non-dominated (physical qubits, T_success) operating points per "
          "benchmark, median over the suite",
          float(np.median(rh_w)), 0,
          patterns=[(r"median of \$(\d+)\$ non-dominated operating points", 1),
                    (r"median \$(\d+)\$ operating points", 1)])
    L.add("numFrontierRushhourMax",
          "largest frontier width over the suite", max(rh_w), 0)
    b_w = {n: float(np.median([len(f) for f in base[n].values()]))
           for n in BASELINES if base.get(n)}
    w_lo = min(b_w, key=lambda n: b_w[n])
    w_hi = max(b_w, key=lambda n: b_w[n])
    for name in BASELINES:
        if name in b_w:
            L.add(f"numFrontier{MACRO_SYSTEM[name]}",
                  f"{name}: median frontier width over the benchmarks it "
                  "compiles, swept over the same code distances",
                  b_w[name], 0)
    L.add("numFrontierBaselineLo",
          f"smallest per-baseline median frontier width ({w_lo})",
          b_w[w_lo], 0,
          patterns=[(r"static designs' \$(\d+)\$--\$\d+\$", 1)])
    L.add("numFrontierBaselineHi",
          f"largest per-baseline median frontier width ({w_hi})",
          b_w[w_hi], 0,
          patterns=[(r"static designs' \$\d+\$--\$(\d+)\$", 1)])
    L.add("numFrontierBaselineMax",
          "widest single baseline frontier anywhere in the suite",
          max(max(len(f) for f in base[n].values()) for n in BASELINES
              if base.get(n)), 0)

    # ---- cost against the field -----------------------------------------
    L.section("Cost against the field, per benchmark family")
    bound, sysd = E._bound_decomposition(invs)
    qs_by_circ = {}
    for name in E.GAP_SYSTEMS:
        for c, (p, t, _) in sysd.get(name, {}).items():
            if c in bound:
                qs_by_circ.setdefault(c, {})[name] = p * t
    rel = {c: {n: v / min(e.values()) for n, v in e.items()}
           for c, e in qs_by_circ.items() if e}
    reps = {}
    for c, e in rel.items():
        fam = c.rsplit("_n", 1)[0]
        key = (len(e), int(c.rsplit("_n", 1)[1]))
        if fam not in reps or key > reps[fam][0]:
            reps[fam] = (key, c)
    fam_vals = [rel[c].get("RushHour", float("inf"))
                for _, c in reps.values()]
    cheapest = sum(1 for v in fam_vals if v <= 1.0 + 1e-12)
    within = sum(1 for v in fam_vals if 1.0 + 1e-12 < v <= 1.02)
    L.add_literal(
        "numFamilies",
        "benchmark families, each represented by the widest instance every "
        "system priced (the cost-overview figure's representatives)",
        len(fam_vals),
        patterns=[(r"of \$?(\d+)\$? families", 1),
                  (r"of \$?(\d+)\$? and on par", 1)])
    L.add_literal(
        "numFamiliesCheapest",
        "families whose representative RushHour runs at the least "
        "qubit-seconds of any system",
        cheapest,
        patterns=[(r"cheapest system on \$?(\d+)\$? of \$?\d+\$?", 1)])
    L.add_literal(
        "numFamiliesWithinTwoPercent",
        "further families where RushHour is within 2% of the cheapest system",
        within,
        patterns=[(r"on par at \$(\d+)\$ families", 1)])

    # ---- reconfiguration ablation ---------------------------------------
    L.section("Frozen-configuration ablation")
    frozen_ok = defaultdict(set)
    for r in E.load_rows("rushhour", "static"):
        frozen_ok[r["circuit"]].add(r["selector"])
    seen, per_circ = set(), defaultdict(lambda: [0, 0])
    hx, alive = [], []
    for r in E.load_rows("rushhour", "base"):
        key = (r["circuit"], r["selector"])
        if key in seen or r["circuit"] not in invs:
            continue
        seen.add(key)
        survives = r["selector"] in frozen_ok[r["circuit"]]
        per_circ[r["circuit"]][0] += 1
        per_circ[r["circuit"]][1] += 0 if survives else 1
        hx.append(E.headroom(r, invs))
        alive.append(survives)
    removed = [v[1] / v[0] for v in per_circ.values()]
    L.add("numFrozenRemoved",
          "share of a benchmark's operating points that stop compiling when "
          "the free-space configuration is frozen after placement, median "
          "over the suite",
          100.0 * float(np.median(removed)), 0,
          patterns=[(r"removes a median \$(\d+)\\%\$", 1)])
    L.add("numFrozenRemovedMax",
          "largest such share over the suite", 100.0 * max(removed), 0,
          patterns=[(r"up to \$(\d+)\\%\$", 1)])
    hx, alive = np.array(hx), np.array(alive, dtype=float)
    band = (hx >= 1.5) & (hx < 3.0)
    L.add("numFrozenSurvivesTight",
          "share of operating points at 1.5-3 tiles per qubit that survive "
          "the freeze, pooled over the suite",
          100.0 * float(alive[band].mean()), 0,
          patterns=[(r"only \$(\d+)\\%\$ survive", 1)])
    below = hx < 1.5
    L.add_literal(
        "numFrozenSurvivesBelowTight",
        "operating points below 1.5 tiles per qubit that survive the "
        f"freeze, of the {int(below.sum())} the sweep compiles there",
        int(alive[below].sum()))

    # ---- overhead hiding -------------------------------------------------
    L.section("Makespan against the dependency floor")
    hr, over, tele, cult = _headroom_series()
    over_bins = _binned_medians(hr, over)
    spacious = [m for x, m in over_bins if x >= 5.0]
    L.add("numFloorHeadroom",
          "makespan over the circuit's dependency floor with layout "
          "headroom: the largest bin median among the hiding-dynamism "
          "figure's tiles-per-qubit bins centred at or above five",
          max(spacious), 1,
          patterns=[(r"within \$([\d.]+)\\times\$ of the (?:dependency )?floor", 1),
                    (r"executes at \$([\d.]+)\\times\$ its circuit-model", 1),
                    (r"within \$([\d.]+)\\times\$ of its dependency floor", 1)])
    tight = over[hr < 2.0]
    L.add("numFloorTightLo",
          "same ratio pooled over every program packed below two tiles per "
          "qubit, median",
          float(np.median(tight)), 1,
          patterns=[(r"the median is \$([\d.]+)\\times\$", 1)])
    L.add("numFloorTightHi",
          "same ratio in the tightest bin of the figure "
          f"({over_bins[0][0]:.2f} tiles per qubit), median",
          over_bins[0][1], 1,
          patterns=[(r"rising to \$([\d.]+)\\times\$", 1)])
    serial = _static_serialization()
    tightest = min(serial, key=lambda n: serial[n][1])
    L.add("numFloorStatic",
          "the tightest static design's equivalent: "
          f"{tightest} holds the fewest tiles per qubit "
          f"({serial[tightest][1]:.2f}) and its shortest schedule sits this "
          "many times over the same dependency floor, median over the suite",
          serial[tightest][0], 0)
    L.add("numFloorStaticPooled",
          f"the same pooled convention as \\numFloorTightLo applied to "
          f"{tightest}: every one of its configurations packed below two "
          "tiles per qubit, makespan over the same dependency floor, median",
          _static_pooled_tight(tightest), 0,
          patterns=[(r"against \$(\d+)\\times\$ for the tightest static "
                     r"design", 1)])

    L.section("Concurrent work")
    L.add("numTeleportedShare",
          "share of CNOTs served by teleportation, median over the feasible "
          "programs of the sweep",
          float(np.nanmedian(tele)), 0,
          patterns=[(r"Teleportation serves \$(\d+)\\%\$", 1)])
    cult_bins = [m for _, m in _binned_medians(hr, cult)]
    L.add("numCultivationsLo",
          "magic states cultivating at once (cultivation tile-timesteps over "
          "schedule timesteps): smallest bin median, the packed layouts",
          min(cult_bins), 1,
          patterns=[(r"\$([\d.]+)\$--\$\d+\$ magic states cultivate", 1),
                    (r"median \$\{\\sim\}([\d.]+)\$ cultivations", 1)])
    L.add("numCultivationsHi",
          "same, largest bin median", max(cult_bins), 0,
          patterns=[(r"\$[\d.]+\$--\$(\d+)\$ magic states cultivate", 1),
                    (r"and \$\{\\sim\}(\d+)\$ beyond three tiles", 1)])

    # ---- per-shot error budget -------------------------------------------
    L.section("Per-shot error budget")
    _bins, ebx, ebm = E.error_budget_bins(invs, rh)
    comp = {n: ebm[i] for i, n in enumerate(E.ERROR_COMPONENTS)}
    L.add("numErrorIdleMax",
          "idle exposure's share of the per-shot error budget: the largest "
          "bin median of the error-budget figure, over the frontier "
          f"programs binned by tiles per qubit (at {ebx[int(comp['idle'].argmax())]:.2f} "
          "tiles per qubit)",
          comp["idle"].max(), 0,
          patterns=[(r"Idle exposure peaks at \$(\d+)\\%\$", 1)])
    L.add("numErrorMagicTight",
          "magic-state error's share in the tightest bin "
          f"({ebx[0]:.2f} tiles per qubit)",
          comp["magic"][0], 0,
          patterns=[(r"magic-state error takes \$(\d+)\\%\$", 1)])
    L.add("numErrorMergeTight",
          "merge exposure's share in the same tightest bin",
          comp["merge"][0], 0,
          patterns=[(r"and merges \$(\d+)\\%\$ behind", 1)])
    L.add("numErrorMergeMax",
          "merge exposure's largest bin median anywhere in the figure",
          comp["merge"].max(), 1)
    L.add_literal(
        "numErrorMergeBound",
        "that maximum as a whole-percent ceiling, the way the caption "
        f"states it as a bound [{comp['merge'].max():.6g}]",
        _ceil(comp["merge"].max(), 0),
        patterns=[(r"Merges stay below \$(\d+)\\%\$", 1)])
    L.add("numErrorMotionMax",
          "patch motion's largest bin median anywhere in the figure",
          comp["motion"].max(), 2)
    L.add_literal(
        "numErrorMotionBound",
        "that maximum as a one-decimal ceiling, the way the caption states "
        f"it as a bound [{comp['motion'].max():.6g}]",
        _ceil(comp["motion"].max(), 1),
        patterns=[(r"motion below \$([\d.]+)\\%\$", 1)])
    idle, magic = comp["idle"], comp["magic"]
    parity = None
    for j in range(len(ebx) - 1):
        d0, d1 = idle[j] - magic[j], idle[j + 1] - magic[j + 1]
        if d0 > 0 >= d1:
            f = d0 / (d0 - d1)
            parity = math.exp(math.log(ebx[j])
                              + f * (math.log(ebx[j + 1])
                                     - math.log(ebx[j])))
            break
    L.add("numErrorMagicParity",
          "tiles per qubit at which magic-state error reaches parity with "
          "idle exposure: the crossing of the two bin-median curves, "
          "interpolated in log space between the bracketing bins",
          parity, 0)

    # ---- cost of dynamism ------------------------------------------------
    L.section("Cost of dynamism")
    dyn = E.dynamism_totals()
    tight = dyn[E.DYNAMISM_BINS[0]]
    spacious = dyn[E.DYNAMISM_BINS[-1]]
    L.add("numDynamismGatesPerReshapeTight",
          "ancilla-served gates (CNOTs, teleported CNOTs, and magic merges) "
          "per reshape issued, pooled over every feasible program below two "
          "tiles per qubit",
          tight["gates"] / tight["resh"], 0,
          patterns=[(r"one per \$\{\\sim\}(\d+)\$ ancilla-served gates",
                     1)])
    hadamards = tight["h"] / tight["rot"]
    L.add_literal(
        "numDynamismHadamardsPerRotationTight",
        "Hadamards per physical patch rotation over the same programs, "
        "rounded to the nearest thousand as the prose's ~ prints it "
        f"[{hadamards:.6g}]",
        f"{int(round(hadamards, -3)):,}".replace(",", "{,}"),
        patterns=[(r"one in \$\{\\sim\}([\d{},]+)\$ Hadamards", 1)],
        paper=str(int(round(hadamards, -3))))
    L.add("numDynamismMotionShareTight",
          "patch motion's share of occupied space-time over the same "
          "programs (motion blocks over active volume)",
          100.0 * tight["motion"] / tight["active"], 2,
          patterns=[(r"patch motion holds \$([\d.]+)\\%\$", 1)])
    L.add_literal(
        "numDynamismZeroSpacious",
        "dynamism mechanisms (reshapes, rotations, patch motion) that are "
        "exactly zero over every feasible program at five or more tiles "
        "per qubit, of three",
        sum(1 for k in ("resh", "rot", "motion") if spacious[k] == 0))

    # ---- hardware sensitivity --------------------------------------------
    L.section("Hardware sensitivity arms")
    arms = E.sensitivity_arms(invs)
    by_setting = {a["setting"][:3]: a for a in arms
                  if a["setting"][3] == E.SENSITIVITY_RH}
    fast = by_setting[(1e-6, 1e-3, 0.0)]
    slow = by_setting[(100e-6, 1e-3, 0.0)]
    default = next(a for a in arms if a["default"])
    walking = next(a for a in arms
                   if a["setting"][3] == E.SENSITIVITY_RH2)
    for tag, arm, lbl in (("Fast", fast, "1 us"), ("Slow", slow, "100 us")):
        vals = list(arm["matched"].values())
        L.add(f"numSensitivity{tag}MatchedLo",
              f"at t_r = {lbl}, the smallest per-system median T_success "
              "ratio at matched qubits, everything re-priced through the "
              "same pipeline",
              min(vals), 1,
              patterns=[(r"matched speedups \$([\d.]+)\$--", 1)]
              if tag == "Fast" else
              [(r"per-system medians \$([\d.]+)\$--", 1)])
        L.add(f"numSensitivity{tag}MatchedHi",
              f"at t_r = {lbl}, the largest of the same medians",
              max(vals), 1,
              patterns=[(r"matched speedups \$[\d.]+\$--\$([\d.]+)"
                         r"\\times\$", 1)] if tag == "Fast" else
              [(r"per-system medians \$[\d.]+\$--\$([\d.]+)"
                r"\\times\$", 1)])
    L.add("numSensitivityBoundGap",
          "RushHour's geomean qubit-seconds gap to the FLASQ bound at the "
          "default setting of the sensitivity table (walking priced at the "
          "resting rate)",
          default["rh_gap"], 1,
          patterns=[(r"widens the bound gap from \$([\d.]+)\\times\$",
                     1)])
    doubled = by_setting[(10e-6, 1e-3, 2e-3)]
    L.add("numSensitivityBoundGapDoubleMotion",
          "the same gap with every slid-over tile charged twice the "
          "physical error rate",
          doubled["rh_gap"], 1,
          patterns=[(r"bound gap from \$[\d.]+\\times\$ to "
                     r"\$([\d.]+)\\times\$", 1)])
    shifts = []
    for key in ("matched", "qubit_seconds"):
        shifts += [abs(walking[key][n] / default[key][n] - 1.0)
                   for n in default[key] if n in walking[key]]
    shifts += [abs(walking[k] / default[k] - 1.0)
               for k in ("rh_gap", "base_gap", "rh_k", "base_k")]
    L.add("numSensitivityWalkingShift",
          "largest relative move of any aggregate the sensitivity table "
          "reports when RushHour is recompiled at the proven two-round "
          "walking rate: the per-system matched-qubit and qubit-seconds "
          "medians, both bound gaps, and both suite-coverage budgets",
          100.0 * max(shifts), 1,
          patterns=[(r"results move by at most \$([\d.]+)\\%\$", 1),
                    (r"no result moves by more than \$([\d.]+)\\%\$", 1)])

    # ---- compiler policies -----------------------------------------------
    L.section("Compiler-policy ablations")
    policies = E.policy_ratios(rh)
    L.add("numPolicyTeleportTimeMax",
          "removing teleportation: the largest matched-qubit T_success "
          "ratio to the full compiler over the suite",
          max(policies["teleportation"]["time"]), 1,
          patterns=[(r"removing it costs up to \$([\d.]+)\\times\$", 1)])
    L.add("numPolicyTeleportReshapeMax",
          "the same ablation's largest reshape ratio, over the programs "
          "both compilers produce",
          max(policies["teleportation"]["reshape"]), 0,
          patterns=[(r"and up to \$(\d+)\\times\$ in reshapes", 1)])
    L.add("numPolicyLookaheadReshapeMax",
          "removing lookahead selection: the largest reshape ratio under "
          "the same convention",
          max(policies["lookahead selection"]["reshape"]), 0,
          patterns=[(r"removing lookahead costs up to \$(\d+)"
                     r"\\times\$", 1)])
    L.add("numPolicyPlacementMax",
          "committing to a single placement strategy: per benchmark the "
          "worst member's matched-qubit T_success ratio against the pooled "
          "portfolio front, largest over the suite",
          max(policies["placement portfolio"]["time"]), 1,
          patterns=[(r"single member by up to \$([\d.]+)\\times\$", 1)])

    # ---- compile cost ----------------------------------------------------
    L.section("Compile cost")
    per_circuit, seen, all_s = defaultdict(set), set(), []
    for r in E.load_rows("rushhour", "base"):
        if not r.get("compile_s"):
            continue
        key = (r["circuit"], r["selector"], r["compile_s"])
        if key in seen:
            continue
        seen.add(key)
        per_circuit[r["circuit"]].add((r["selector"], float(r["compile_s"])))
        all_s.append(float(r["compile_s"]))
    counts = [len(v) for v in per_circuit.values()]
    cpu_min = [sum(s for _, s in v) / 60.0 for v in per_circuit.values()]
    L.add("numSweepCompiles",
          "independent compiles in one circuit's full candidate sweep "
          "(distinct (layout, compile time) programs), median over the suite",
          float(np.median(counts)), 0,
          patterns=[(r"median of \$([\d,{}]+)\$ independent compiles", 1)])
    L.add("numSweepCpuMinutes",
          "CPU-minutes of one circuit's full candidate sweep, median over "
          "the suite", float(np.median(cpu_min)), 0,
          patterns=[(r"median of \$(\d+)\$ CPU-minutes", 1)])
    L.add("numCompileMedianSeconds",
          "wall-clock seconds of one compile, median over every compile of "
          f"the sweep ({len(all_s):,} compiles)",
          float(np.median(all_s)), 1,
          patterns=[(r"median candidate in \$([\d.]+)\\,\$s", 1),
                    (r"Half finish within \$([\d.]+)\$", 1)])
    L.add("numCompileNinetyNinthSeconds",
          "99th percentile of the same distribution; the paper renders this "
          "as \"within a minute\"",
          float(np.percentile(all_s, 99)), 0)

    # ---- fairness --------------------------------------------------------
    L.section("Fairness arms")
    grant = _epsilon_grant()
    L.add("numEpsilonGrantMedian",
          "with the feasibility cutoff removed for the baselines only "
          "(every design keeps its points past p = 1/e, priced through the "
          "same T = W e^eps), the best granted baseline's T_success over "
          "RushHour's, median over the (benchmark, chip budget) cells of "
          "the chip-size grid where RushHour is otherwise the only "
          "feasible system",
          float(np.median(grant["cells"])), 0,
          patterns=[(r"remains a median \$(\d+)\\times\$ behind", 1)])
    L.add_literal(
        "numEpsilonGrantCells",
        "cells behind that median",
        len(grant["cells"]))

    L.add("numTacoFairnessFloor",
          "weakest of the TACO matched-pricing sensitivity arms: the "
          "smallest per-arm median T_success ratio at matched qubits, over "
          "the arms of experiments/taco_fairness.py",
          _taco_fairness_weakest(), 2,
          patterns=[(r"never fell below \$([\d.]+)\\times\$", 1)])
    return L


# ── emit ─────────────────────────────────────────────────────────────────

HEADER = """% Generated by benchmarks/plot/emit_numbers.py from the CSVs in
% benchmarks/data/. Do not edit: regenerate with `make figures`.
%
% Each macro carries the value as the paper prints it; the comment above it
% names the convention and the unrounded value. `emit_numbers.py --check`
% compares these against the prose.
"""


def write(ledger: Ledger, outdir: str) -> str:
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "numbers.tex")
    with open(path, "w") as f:
        f.write(render(ledger))
    return path


def render(ledger: Ledger) -> str:
    lines = [HEADER.rstrip()]
    for item in ledger.numbers:
        if not item.name.isalpha():
            raise SystemExit(
                f"macro name {item.name!r} is not a TeX control word: names "
                "must be letters only, or LaTeX silently typesets the digits")
    for item in ledger.items:
        if isinstance(item, str):
            lines += ["", "% " + "-" * 66, f"% {item}", "% " + "-" * 66]
            continue
        raw = "" if item.raw is None else f" [{item.raw:.6g}]"
        if item.body != item.value:
            raw += f"; computed {item.value}, printed as {item.body}"
        wrapped = _wrap(f"{item.convention}{raw}")
        lines.append("")
        lines += [f"% {w}" for w in wrapped]
        lines.append(f"\\newcommand{{\\{item.name}}}{{{item.body}}}")
    return "\n".join(lines) + "\n"


def _wrap(text: str, width: int = 74) -> list[str]:
    words, out, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        out.append(cur)
    return out


# ── check ────────────────────────────────────────────────────────────────

# Commands whose arguments are structural, never claims.
_STRUCTURAL = (
    "cite", "label", "ref", "eqref", "secref", "figref", "tabref", "input",
    "includegraphics", "bibliography", "bibliographystyle", "documentclass",
    "usepackage", "vspace", "hspace", "setlength", "def", "newcommand",
    "resizebox", "scalebox", "rule", "multicolumn", "cmidrule", "begin",
    "end", "itemsep", "arraycolsep", "tabcolsep", "columnwidth",
)
_COMMENT_RE = re.compile(r"(?<!\\)%.*$")
_PLUMBING = (
    # structural commands, with their optional and braced arguments in
    # either order (\begin{inparaenum}[(1)], \includegraphics[width=..]{..})
    re.compile(r"\\(?:" + "|".join(_STRUCTURAL) + r")\*?"
               r"(?:\{[^{}]*\}|\[[^\]]*\])*"),
    re.compile(r"\\rqa\{\d+\}"),          # the RQ answer boxes' index
    re.compile(r"\\\\\[[^\]]*\]"),        # row break with extra leading
    re.compile(r"\{@\{[^{}]*\}[^{}]*\}"), # tabular column specifications
    re.compile(r"\[[a-zA-Z]+=[^\]]*\]"),  # key=value option lists
    re.compile(r"\((\d+)\)(?=~|\s*\\textbf)"),   # enumeration step markers
    re.compile(r"\bChallenge \d+:"),
    re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:pt|mm|cm|em|ex|in|bp)\b"),
)
_NUMBER_RE = re.compile(r"(?<![\w.])(\d+(?:\{,\}\d+|,\d\d\d)*(?:\.\d+)?)")
_INPUT_RE = re.compile(r"\\input\{([^}]+)\}")


def _normalize(number: str) -> str:
    return number.replace("{,}", "").replace(",", "")


def paper_sources(paper_dir: str) -> list[str]:
    """main.tex plus the section files it actually inputs, in reading order.
    A commented-out \\input is not part of the paper, so its numbers are not
    the paper's, and the generated macro file is definitions rather than
    prose."""
    main = os.path.join(paper_dir, "main.tex")
    files = [main]
    with open(main) as f:
        for line in f:
            if line.lstrip().startswith("%"):
                continue
            for name in _INPUT_RE.findall(_COMMENT_RE.sub("", line)):
                if name.replace("\\", "/").endswith("figures/numbers"):
                    continue  # generated macro definitions, not prose
                path = os.path.join(paper_dir, name)
                if not path.endswith(".tex"):
                    path += ".tex"
                if os.path.exists(path):
                    files.append(path)
    return files


def read_prose(paper_dir: str):
    """The paper's live prose as one normalized string, with a per-character
    map back to (file, line). Comment lines, comment tails, and LaTeX
    plumbing are dropped first."""
    text, index = [], []
    for path in paper_sources(paper_dir):
        rel = os.path.relpath(path, paper_dir)
        with open(path) as f:
            for lineno, line in enumerate(f, 1):
                if line.lstrip().startswith("%"):
                    continue
                line = _COMMENT_RE.sub("", line)
                for pat in _PLUMBING:
                    line = pat.sub(" ", line)
                line = line.strip()
                if not line:
                    continue
                if text:
                    text.append(" ")
                    index.append((rel, lineno))
                text.append(line)
                index.extend([(rel, lineno)] * len(line))
    return "".join(text), index


def check(ledger: Ledger, paper_dir: str) -> int:
    prose, index = read_prose(paper_dir)
    covered = bytearray(len(prose))

    rows, mismatches = [], 0
    for item in ledger.numbers:
        found = []
        for pattern, group in item.patterns:
            for m in re.finditer(pattern, prose):
                found.append(_normalize(m.group(group)))
                for i in range(*m.span(group)):
                    covered[i] = 1
        if not item.patterns or not found:
            status = "ABSENT"
        elif all(v == item.expected for v in found):
            status = "PASS"
        else:
            status = "MISMATCH"
            mismatches += 1
        rows.append((item.name, item.value, item.expected, found, status))

    width = max(len(r[0]) for r in rows)
    print(f"{'macro':<{width}}  {'computed':>9}  {'in paper':<24}  status")
    print("-" * (width + 46))
    for name, value, expected, found, status in rows:
        shown = ", ".join(dict.fromkeys(found)) if found else "-"
        note = "" if expected == value else f"  (printed as {expected})"
        print(f"{name:<{width}}  {value:>9}  {shown:<24}  {status}{note}")
    checked = sum(1 for r in rows if r[4] != "ABSENT")
    print(f"\n{len(rows)} macros, {checked} carried by the prose, "
          f"{mismatches} MISMATCH")

    uncovered = []
    for m in _NUMBER_RE.finditer(prose):
        if any(covered[i] for i in range(*m.span(1))):
            continue
        rel, lineno = index[m.start(1)]
        lo = max(0, m.start(1) - 55)
        hi = min(len(prose), m.end(1) + 45)
        uncovered.append((rel, lineno, m.group(1),
                          "..." + prose[lo:hi].strip() + "..."))
    print(f"\nunmatched prose numbers ({len(uncovered)}):")
    for rel, lineno, value, ctx in uncovered:
        print(f"  {rel}:{lineno:<4} {value:>10}  {ctx}")

    stale = _check_generated(ledger, paper_dir)
    return 1 if mismatches or stale else 0


def _check_generated(ledger: Ledger, paper_dir: str) -> int:
    """The paper compiles against a checked-in numbers.tex, because Overleaf
    cannot run this script. That copy is what the PDF prints, so it drifting
    from the data is the failure this catches."""
    path = os.path.join(paper_dir, "figures", "numbers.tex")
    if not os.path.exists(path):
        print(f"\nnumbers.tex: MISSING at {path}")
        return 1
    with open(path) as f:
        on_disk = f.read()
    if on_disk == render(ledger):
        print("\nnumbers.tex: up to date with the data")
        return 0
    print(f"\nnumbers.tex: STALE -- {path} differs from the data; "
          "regenerate with `make figures`")
    return 1


# ── entry point ──────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--check", nargs="?", const=os.environ.get("PAPER_DIR", ""),
        default=None, metavar="PAPER_DIR",
        help="compare the computed values against the paper sources in "
             "PAPER_DIR (defaults to $PAPER_DIR) instead of writing "
             "numbers.tex")
    args = ap.parse_args()

    ledger = compute()
    if args.check is None:
        path = write(ledger, os.environ.get("FIG_DIR", "figures"))
        print(f"wrote {path} ({len(ledger.numbers)} values)")
        return 0
    if not args.check:
        ap.error("--check needs a paper directory (or $PAPER_DIR set)")
    return check(ledger, args.check)


if __name__ == "__main__":
    raise SystemExit(main())
