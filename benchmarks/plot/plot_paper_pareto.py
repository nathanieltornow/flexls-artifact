"""Pareto fronts of physical qubits vs expected time-to-success.

Reads the paper sweep artifacts:

  benchmarks/data/rushhour.csv          rushhour_sweep output, arm base
  benchmarks/data/invariants.csv        per-circuit FLASQ Algorithm-1
                                            invariants (optimistic table,
                                            adjacent dist) + merge floor

and produces two figures:

  paper-pareto        per-circuit (phys, T_success) fronts: the compiled
                          frontier against the FLASQ optimistic floor and the
                          circuit-aware (merge-limited) floor, with iso
                          qubit-time guides and the min qubit-time knee.
  paper-pareto-gap    ECDFs over all circuits of the frontier-wide gap
                          ratios: time at matched qubits, qubits at matched
                          time, against both floors.
  paper-logical       per-circuit fronts in pure logical units — tiles vs
                          timesteps — against the FLASQ floor and Litinski's
                          three static block architectures (compact /
                          intermediate / fast, arXiv:1808.02892 SV), which
                          exist only as isolated points and have no design
                          below the compact block's 1.5n + 3 tiles.

Floor pricing mirrors src/flasq.rs / src/ler.rs (Huggins et al. 2025,
arXiv:2511.08508, Alg. 1 + Eqs. D6-D9): L = max(V/A, t_react*D), S = L*Q + V,
P = exp(-(p_cyc*d*S_cliff + p_mag*M)), T_success = t_cyc*d*L / P, with the
circuit-aware variant additionally taking L = max(L, merge floor). Points on
either side must satisfy FLASQ's feasibility convention P > 1/e.

Every method is priced through that same pipeline with one exposure
convention: S_cliff counts tile-timesteps that hold live logical information
(data patches, merges and busses in use, reaction stalls); vacuum tiles are
free and magic-state production spacetime is excluded (its error enters
end-to-end through p_mag). O3LS and PureMagic report measured occupied
blocks in their artifacts and liblsqecc its streamed active volume; LSQCA
and the Litinski blocks use footprint x makespan, which their packed
layouts make tight (see the per-front docstrings).

Magic-state production follows each design's own architecture. PureMagic
cultivates on in-layout dual-purpose ancillas; its frontier pools the
published omega = 1 and unbounded scheduling arms, each design simulated
at the per-distance cultivation occupancy of src/data/cultivation_table.tsv.
liblsqecc's layouts carry production themselves (distillation region or
in-layout respawn tile). LSQCA is simulated with its native factory supply
(one state per 15 beats per factory, over the point/line-SAM x banks x
factories matrix), so its timesteps already include supply stalls; since
its factories are footprint-free by convention, production area is
recharged as FLASQ cultivation. The Litinski blocks and O3LS get
cultivation added FLASQ-style, with its amortized tile demand joining the
footprint. TACO instead pays integer producer tiles under matched pricing
(factory_tiles = k * producers), so its footprint carries production
directly and no amortized cultivation area is added.

Reaction pricing is uniform: RushHour carries its measured
reaction-exact makespan in the artifact, and PureMagic's timesteps are
its artifact schedules replayed under the same reaction-exact
critical-path rule (each dependent T waits out the decode of its
predecessor), so both are measured. Every design whose scheduler does
not model decode latency (Litinski blocks, LSQCA, liblsqecc, O3LS) pays
the serial reaction bound steps + t_react * T-count. TACO's matched
schedules carry their reaction delays and supply stalls internally
(run_taco matched_schedule) and are used as scheduled.
"""

import csv
from collections import defaultdict
import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

from paper_plotting import COLORS, figsize, save, setup, times_formatter, disp

setup(latex=False)

# The data directory every reader uses; RUSHHOUR_DATA points the whole
# figure pipeline at a regenerated copy.
DATA = os.environ.get("RUSHHOUR_DATA") or os.path.join(os.path.dirname(__file__), "..", "data")


_ROWS_CACHE = {}


def rows(system, arm=None, data_dir=None):
    """Rows of ``<data_dir>/<system>.csv`` as dicts, in file order. A system
    swept under several configurations carries each sweep's name in an
    ``arm`` column: ``arm`` selects one (a string) or several (a collection)
    of them, and None returns every row. Each file is parsed once per
    process; callers share the row dicts and must not mutate them."""
    path = os.path.join(data_dir or DATA, f"{system}.csv")
    out = _ROWS_CACHE.get(path)
    if out is None:
        with open(path) as f:
            out = _ROWS_CACHE[path] = list(csv.DictReader(f))
    if arm is None:
        return list(out)
    arms = {arm} if isinstance(arm, str) else set(arm)
    return [r for r in out if r["arm"] in arms]

# noise parameters of benchmarks/suite/paper.toml
P_PHYS, P_TH, C_CYC = 1e-3, 0.01, 0.03
T_CYC, T_REACT = 1e-6, 10e-6
DS = range(3, 22, 2)
FEAS = math.exp(-1)

# Fixed pre-table cultivation pricing (NoiseParams legacy_cultivation).
LEGACY_V_CULT = 2.0
LEGACY_P_MAG = 1e-6

# Optimistic-column per-T lattice-surgery volume beyond the reaction wait
# (FLASQ Table IV; mirrors src/flasq.rs v_t).
T_SURGERY_OPT = 2.5


def _cultivation_table():
    """d -> (vcult_factor, p_mag, occupancy_rounds) from
    src/data/cultivation_table.tsv — the same table src/ler.rs compiles in
    (derived by tools/derive_cultivation_table.py at p_phys=1e-3,
    p_cult<=1e-6)."""
    path = os.path.join(os.path.dirname(__file__), "..", "..",
                        "src", "data", "cultivation_table.tsv")
    table = {}
    with open(path) as f:
        for line in f:
            if line.startswith("#") or line.startswith("d\t"):
                continue
            d, vf, pm, occ = line.rstrip("\n").split("\t")
            table[int(d)] = (float(vf), float(pm), int(occ))
    return table


_CULT = _cultivation_table()


def v_cult(d):
    """Expected cultivation spacetime per T state at distance d, in blocks
    (FLASQ vcult_factor); mirrors NoiseParams::v_cult."""
    return _CULT[d][0]


def p_mag(d):
    """End-to-end cultivated-T error of the selected cultivation
    configuration; mirrors NoiseParams::p_mag."""
    return _CULT[d][1]


def occ_rounds(d):
    """Logical rounds a cultivation occupies its patch at distance d;
    mirrors the occupancy the RushHour sweep charges per distance."""
    return _CULT[d][2]


def v_t_opt(d, t_react):
    """Full optimistic per-T volume in blocks: t_react + 2.5 + vcult_factor(d)
    (mirrors src/flasq.rs v_t, Mode::Optimistic)."""
    return t_react + T_SURGERY_OPT + v_cult(d)

# One hero color; muted, colorblind-safe baselines (Paul Tol's muted set).
THEME = {
    "RushHour": {"color": "#0077BB", "marker": "o", "linestyle": "-", "lw": 1.9, "hatch": ""},
    "FLASQ floor": {"color": "#222222", "marker": "", "linestyle": ":", "lw": 1.2},
    "Litinski": {"color": "#228833", "marker": "D", "linestyle": "-.", "lw": 1.0, "hatch": "//"},
    "O3LS": {"color": "#AA3377", "marker": "s", "linestyle": "-", "lw": 1.0, "hatch": "xx"},
    "LSQCA": {"color": "#EE7733", "marker": "^", "linestyle": "-", "lw": 1.0, "hatch": "||"},
    "PureMagic": {"color": "#DDCC77", "marker": "P", "linestyle": "-", "lw": 1.0, "hatch": ".."},
    "DASCOT": {"color": "#CC6677", "marker": "v", "linestyle": "-", "lw": 1.0, "hatch": "\\\\"},
    "liblsqecc": {"color": "#8C8C8C", "marker": "X", "linestyle": "-", "lw": 1.0, "hatch": "++"},
    "TACO": {"color": "#009988", "marker": "<", "linestyle": "-", "lw": 1.0, "hatch": "--"},
}

PANELS = ["draper_n24", "qft_n24", "ising1d_n100"]

"""Two representative frontiers for the compact single-column figure:
a small T-heavy circuit and a wide one, spanning the suite's regimes."""
DUO_PANELS = ["qft_n24", "ising1d_n100"]

def p_cyc(d, extra=0.0):
    """Per-tile per-cycle logical error rate; `extra` adds physical error
    on top of P_PHYS (e.g. a motion penalty on sliding patches)."""
    return C_CYC * (P_TH / (P_PHYS + extra)) ** (-(d + 1) / 2.0)


def phys_near_square(n_tot, d):
    nx = math.isqrt(n_tot)
    if nx * nx < n_tot:
        nx += 1
    ny = -(-n_tot // nx)
    return 2 * (nx * (d + 1) - 1) * (ny * (d + 1) - 1) - 1


def ancilla_ladder(q):
    cap, out, a = 40 * q + 50, [], 1
    while a <= cap:
        out.append(a)
        a = a + 1 if a < 64 else int(a * 1.25) + 1
    return out


def floor_front(inv, circuit_aware):
    q, m, dm, lm, vc = inv
    pts = []
    for d in DS:
        t_react = T_REACT / (d * T_CYC)
        v = vc + v_t_opt(d, t_react) * m
        for a in ancilla_ladder(q):
            l = max(v / a, t_react * dm)
            if circuit_aware:
                l = max(l, lm)
            s = l * q + v
            # Peel only the cultivation component; the T merge volume stays
            # error-exposed (optimistic cultivation multiplier is 1.0).
            s_cliff = max(s - v_cult(d) * m, 0.0)
            p = math.exp(-(p_cyc(d) * d * s_cliff + p_mag(d) * m))
            if p > FEAS:
                pts.append((phys_near_square(q + a, d), T_CYC * d * l / p))
    return pareto(pts)


def pareto(pts):
    front, best = [], float("inf")
    for phys, ts in sorted(pts):
        if ts < best:
            best = ts
            front.append((phys, ts))
    return front


def staircase(front, xmax=None):
    """Nonincreasing step curve through the frontier, as plottable arrays.
    The last value extends flat to `xmax`: a frontier point keeps holding at
    any larger budget."""
    xs, ys = [], []
    for i, (phys, ts) in enumerate(front):
        if i:
            xs.append(phys)
            ys.append(ys[-1])
        xs.append(phys)
        ys.append(ts)
    if xmax is not None and xmax > xs[-1]:
        xs.append(xmax)
        ys.append(ys[-1])
    return np.array(xs, dtype=float), np.array(ys, dtype=float)


def _load_meas_depths():
    """circuit -> measurement depth from invariants.csv, for reaction
    rules that charge decode waits per dependent measurement layer."""
    out = {}
    for r in rows("invariants"):
        out[r["circuit"]] = float(r["d_meas"])
    return out


_DMEAS = _load_meas_depths()


def litinski_front(circ):
    """(phys, T_success) frontier of Litinski's three static blocks
    (arXiv:1808.02892 SV), priced through the same Appendix-D pipeline as the
    floors: the blocks consume magic states serially, so the reaction depth is
    the T-count; cultivation spacetime is added FLASQ-style and its amortized
    tile demand joins the footprint. Clifford exposure uses tiles x scheduled
    steps — the block layouts keep every tile in service (data or the busy
    ancilla region) while merges run — but during the additive reaction tail
    no merge is in flight, so only the data patches hold live information and
    only they are charged (two-tile patches in the fast block)."""
    pts = []
    designs = [r for r in rows("litinski") if r["circuit"] == circ]
    for r in designs:
        tiles, steps, m = float(r["tiles"]), float(r["time_steps"]), float(r["n_t"])
        patch_tiles = 2.0 if r["architecture"] == "fast" else 1.0
        data_tiles = patch_tiles * float(r["n"])
        for d in DS:
            t_react = T_REACT / (d * T_CYC)
            # Serial consumption: every rotation's basis waits on the previous
            # decode, so the reaction time adds to each step — exact, not a bound.
            l = steps + t_react * m
            if l == 0.0:
                continue
            s_cliff = tiles * steps + data_tiles * t_react * m
            p = math.exp(-(p_cyc(d) * d * s_cliff + p_mag(d) * m))
            if p <= FEAS:
                continue
            n_tot = math.ceil(tiles + v_cult(d) * m / l)
            pts.append((phys_near_square(n_tot, d), T_CYC * d * l / p))
    return pareto(pts)


def load_taco():
    """TACO geometry, preferring matched cultivation schedules when present.

    Values are ``(cycles, magic, depth, qubits, busy, factory_tiles)``.
    Matched keys are ``(d, k, producers_per_block)``; legacy keys use zero for
    the final component and ``factory_tiles=-1`` as a provenance marker.
    """
    geom = {}
    for r in rows("taco"):
        reaction_cycles = T_REACT / T_CYC
        if math.isclose(reaction_cycles, 1.0):
            cycle_col, busy_col = ("fair_cycles_tr1",
                                   "fair_busy_cycles_tr1")
        elif math.isclose(reaction_cycles, 100.0):
            cycle_col, busy_col = ("fair_cycles_tr100",
                                   "fair_busy_cycles_tr100")
        elif math.isclose(reaction_cycles, 10.0):
            cycle_col, busy_col = "fair_cycles", "fair_busy_cycles"
        else:
            raise ValueError(
                "matched TACO data supports reaction times of "
                "1, 10, or 100 QEC cycles")
        key = (int(r["d"]), int(r["k"]), int(r["producers_per_block"]))
        value = (float(r[cycle_col]), float(r["n_magic"]), 0.0,
                 int(r["n"]), float(r[busy_col]), int(r["factory_tiles"]))
        geom.setdefault(r["circuit"], {})[key] = value
    return geom


def taco_front(circ, geom):
    """TACO-transpiled circuits under matched physical pricing.

    The primary data use the released NWQEC reduction and a reconstructed
    TACO memory/compute architecture swept to four compute blocks; the
    published design is a single block.
    Integer cultivation producers start empty and are tied to their compute
    block; their distance-dependent production periods, reaction delays, and
    both transfer legs are present in the schedule. The footprint is the
    ``1.5n + 4k`` data/compute area (the published design is a single
    compute block, ``1.5n + 4``) plus producer tiles.
    """
    pts = []
    t_react_cycles = T_REACT / T_CYC
    for (d, k, _producers), (sched, m, dep, q, busy, factory) in \
            geom.get(circ, {}).items():
        if m and d < 5:
            continue
        matched = factory >= 0
        if not matched and k > q + 3:
            continue
        l_cycles = sched if matched else max(sched, t_react_cycles * dep)
        if l_cycles == 0.0:
            continue
        if matched:
            tiles = 1.5 * q + 4 * k + factory
        else:
            tiles = (1.5 * q + 4 * k
                     + (3 * math.ceil((k - 2) / 2) if k > 2 else 0))
        l = l_cycles / d  # logical timesteps
        # a reaction-limited schedule holds the patches longer but adds no
        # bus or compute service beyond the scheduled cycles
        s_cliff = q * l + busy / d
        if matched:
            s_cliff += m * T_REACT / (d * T_CYC)
        p = math.exp(-(p_cyc(d) * d * s_cliff + p_mag(d) * m))
        if p <= FEAS:
            continue
        n_tot = math.ceil(tiles if matched else tiles + v_cult(d) * m / l)
        pts.append((phys_near_square(n_tot, d), T_CYC * l_cycles / p))
    return pareto(pts)


def o3ls_front(circ, geom):
    """(phys, T_success) frontier of the O3LS design, priced through the same
    Appendix-D pipeline as the floors and Litinski blocks. O3LS contributes one
    design per board size (a ladder from the minimal feasible side upward); code
    distance is swept per design, with cultivation added FLASQ-style and its
    amortized tile demand folded into the footprint. Clifford exposure is the schedule's
    measured occupied blocks (patches, busses in use, idle data patches — empty
    routing tiles hold no logical qubit), plus the data patches held alive
    through any reaction stall."""
    pts = []
    for tiles, steps, m, occ, q in geom.get(circ, []):
        for d in DS:
            t_react = T_REACT / (d * T_CYC)
            # O3LS models no decode latency, but its loose scheduler runs
            # rotation layers in parallel, so decode waits accrue per
            # dependent measurement layer, not per T: the circuit's
            # measurement depth is the favorable lower bound on its
            # schedule's T layers. (Litinski, liblsqecc, and LSQCA keep the
            # per-T charge because their own designs consume magic states
            # serially by construction.)
            l = steps + t_react * _DMEAS.get(circ, m)
            if l == 0.0:
                continue
            s_cliff = occ + q * (l - steps)
            p = math.exp(-(p_cyc(d) * d * s_cliff + p_mag(d) * m))
            if p <= FEAS:
                continue
            n_tot = math.ceil(tiles + v_cult(d) * m / l)
            pts.append((phys_near_square(n_tot, d), T_CYC * d * l / p))
    return pareto(pts)


def liblsqecc_front(circ, geom):
    """(phys, T_success) frontier of liblsqecc's compact designs
    (arXiv:2302.02459), priced through the same Appendix-D pipeline as the
    other baselines. One design per generated layout — Litinski's compact
    with the distillation region, and the no-clogging variant that replaces
    it with an in-layout magic-state respawn tile — so the footprint already
    carries production (no amortized cultivation term). Consumption is
    serial through the single port, so the reaction depth is the T-count.
    Clifford exposure is the slicer's measured active volume (data patches
    plus routing/ancilla cells in use per slice — its "other active volume"
    counter, streamed without materializing slices), plus the data patches
    held alive through the serial reaction stall, mirroring the O3LS and
    PureMagic occupied-only convention; empty routing cells and the
    magic-state production region are excluded (production error enters
    through p_mag)."""
    pts = []
    for tiles, steps, m, occ, q in geom.get(circ, []):
        for d in DS:
            t_react = T_REACT / (d * T_CYC)
            # Single respawn tile consumed serially: additive reaction — exact.
            l = steps + t_react * m
            if l == 0.0:
                continue
            s_cliff = occ + q * (l - steps)
            p = math.exp(-(p_cyc(d) * d * s_cliff + p_mag(d) * m))
            if p <= FEAS:
                continue
            pts.append((phys_near_square(tiles, d), T_CYC * d * l / p))
    return pareto(pts)


def load_liblsqecc():
    """liblsqecc logical geometry per circuit: list of (tiles, timesteps,
    magic count, occupied cell-steps, data patches) over its generated
    layouts, best kept by the pricing. Occupied cell-steps is the slicer's
    streamed "other active volume" (data + active routing/ancilla, per
    slice); data patches is the circuit's qubit count (one tile each in the
    compact layouts)."""
    geom = {}
    for r in rows("liblsqecc"):
        if r["status"] != "ok":
            continue
        geom.setdefault(r["name"], []).append((
            int(r["grid_height"]) * int(r["grid_width"]),
            float(r["num_steps"]), float(r["t_count"]),
            float(r["alg_volume"]), float(r["num_qubits"]),
        ))
    return geom


def load_o3ls():
    """O3LS logical geometry per circuit: list of (tiles, timesteps, magic
    count, occupied blocks, data patches) over the board-size ladder."""
    geom = {}
    for r in rows("o3ls"):
        geom.setdefault(r["circuit"], []).append((
            float(r["tiles"]), float(r["time_steps"]), float(r["n_t"]),
            float(r["occupied_blocks"]), float(r["n"]),
        ))
    return geom


def lsqca_front(circ, geom):
    """(phys, T_success) frontier of the LSQCA load/store baseline, priced
    through the same Appendix-D pipeline as the Litinski blocks and O3LS. Each
    SAM design, bank count, and factory count contributes one logical
    (space, timesteps, magic) operating point, its timesteps carrying the
    native 15-beat factory supply's stalls; the code distance is
    swept per point to trace the space-time frontier, with cultivation added
    FLASQ-style and its amortized tile demand folded into the footprint.
    Clifford exposure uses space x makespan: LSQCA packs its memory (the
    artifact's memory_density is the data fraction of the board), so the full
    board is a tight upper bound on occupied blocks — within 1/density."""
    pts = []
    for tiles, steps, m in geom.get(circ, []):
        for d in DS:
            t_react = T_REACT / (d * T_CYC)
            # Serial SK-conditioned branches: each T's decode gates the next
            # instruction, so the reaction time is additive — exact.
            l = steps + t_react * m
            if l == 0.0:
                continue
            s_cliff = tiles * l
            p = math.exp(-(p_cyc(d) * d * s_cliff + p_mag(d) * m))
            if p <= FEAS:
                continue
            n_tot = math.ceil(tiles + v_cult(d) * m / l)
            pts.append((phys_near_square(n_tot, d), T_CYC * d * l / p))
    return pareto(pts)


def load_lsqca():
    """LSQCA logical operating points per circuit: list of (space, timesteps,
    magic count) over the point/line-SAM x banks x factories matrix.
    Timesteps come from the simulator running LSQCA's native factory supply
    (one state per 15 beats per factory), so magic-supply stalls are already
    in the makespan. Magic factories are charged no cell footprint, so
    `space` is CR+SAM only; the pricing recharges production area as FLASQ
    cultivation."""
    geom = {}
    for r in rows("lsqca"):
        geom.setdefault(r["circuit"], []).append(
            (float(r["space"]), float(r["timesteps"]), float(r["n_magic"])),
        )
    return geom


def puremagic_front(circ, geom):
    """(phys, T_success) frontier of the PureMagic dynamic scheduler
    (arXiv:2512.06484), priced through the same Appendix-D pipeline as the
    Litinski blocks and O3LS. PureMagic emits one logical design per circuit
    (footprint + scheduled cycle count); sweeping the code distance traces its
    space-time frontier. Two modeling choices distinguish it from the static
    blocks: it cultivates on dual-purpose ancilla patches, so its footprint
    already carries production cost (no separate cultivation tile term), and
    its timesteps are the artifact schedules replayed under the reaction-exact
    critical-path rule (every dependency edge leaving a T merge waits out the
    decode), so reaction stalls are measured rather than bounded; the
    measurement-depth reaction floor max(steps, t_react * depth) is kept as a
    lower bound. Clifford
    exposure is the simulator's measured occupied blocks (data patches plus
    routing in use; cultivating ancillas are production spacetime, charged
    end-to-end through p_mag), plus the data patches held alive through any
    reaction stall. Each scheduling-window arm contributes its designs; the
    frontier is the Pareto set over their union. A design is simulated at a
    fixed per-cultivation occupancy, so each code distance prices only the
    designs whose occupancy matches occ_rounds(d) — the same per-distance
    cultivation occupancy the RushHour sweep pays."""
    pts = []
    for (tiles, steps, m, mdepth, occ, data_cells, cult,
         raw, occ_raw) in geom.get(circ, []):
        for d in DS:
            if cult != occ_rounds(d):
                continue
            t_react = T_REACT / (d * T_CYC)
            # The replayed stall (steps - raw) was measured at the profiled
            # decode latency; it scales linearly with t_react, floored by
            # the measurement-depth serial bound -- the same repricing rule
            # RushHour's own sensitivity path uses.
            surplus = max(steps - raw, 0.0)
            l = max(raw + surplus * (T_REACT / PM_PROFILED_T_REACT),
                    t_react * mdepth)
            if l == 0.0:
                continue
            s_cliff = occ_raw + data_cells * (l - raw)
            p = math.exp(-(p_cyc(d) * d * s_cliff + p_mag(d) * m))
            if p <= FEAS:
                continue
            pts.append((phys_near_square(tiles, d), T_CYC * d * l / p))
    return pareto(pts)


PM_PROFILED_T_REACT = 1e-5  # decode latency the replay was measured at

# puremagic.csv arms: the published scheduling-window runs (w1, winf) and
# the per-distance cultivation-occupancy re-simulations (w<omega>_c<cycles>,
# one per occupancy_rounds(d) at the distances below 15 that price feasibly).
PUREMAGIC_PUBLISHED_ARMS = ("w1", "winf")


def load_puremagic():
    """PureMagic logical geometry per circuit: list of (footprint tiles,
    timesteps, magic count, measurement depth, occupied blocks, data patches,
    cultivation cycles), one design per published scheduling-window arm
    (omega = 1 and unbounded) and simulated cultivation occupancy (the ``bus`` baseline rows
    in the same artifacts are not read here). The pricing keeps the Pareto
    set over the pooled designs, each distance matched to its occupancy."""
    geom = {}
    for r in rows("puremagic"):
        if r["mode"] != "puremagic":
            continue
        geom.setdefault(r["circuit"], []).append((
            int(r["n_patches"]), float(r["timesteps"]),
            float(r["t_gates"]), float(r["meas_depth"]),
            float(r["occupied_blocks"]), float(r["n_data_cells"]),
            float(r["cultivation_cycles"]),
            float(r.get("timesteps_raw", r["timesteps"])),
            float(r.get("occupied_blocks_raw",
                        r["occupied_blocks"])),
        ))
    return geom


def load():
    invs = {}
    for r in rows("invariants"):
        invs[r["circuit"]] = (
            int(r["q"]), int(r["m"]), int(r["d_meas"]),
            float(r["l_merge"]), float(r["v_cliff_opt"]),
        )
    rh = {}
    for r in rows("rushhour", "base"):
        if float(r["p_success"]) > FEAS:
            rh.setdefault(r["circuit"], []).append(
                (int(r["phys"]), float(r["t_success_s"]))
            )
    return invs, {c: pareto(p) for c, p in rh.items()}






def load_dascot():
    """DASCOT (phys, T_success) frontiers, priced through the same scorer as
    RushHour (eval_artifacts, column-identical CSV), so it overlays on the same
    axes. One frontier per circuit, pooling all seeds and distances that stay
    feasible. Absent if the CSV has not been generated."""
    d = {}
    for r in rows("dascot", "compact"):
        if float(r["p_success"]) > FEAS:
            d.setdefault(r["circuit"], []).append(
                (int(r["phys"]), float(r["t_success_s"]))
            )
    return {c: pareto(p) for c, p in d.items()}


def load_dascot_logical():
    """DASCOT (logical tiles, logical timesteps) points per circuit, from the same
    scored CSV (bounding-box patches x timespan), for the logical-unit figures.
    Empty if the CSV is absent."""
    g = {}
    for r in rows("dascot", "compact"):
        g.setdefault(r["circuit"], []).append(
            (int(r["bbox_patches"]), float(r["timespan"]))
        )
    return g


def iso_guides(ax):
    """Faint diagonals of constant qubit-time (phys * T_success). Drawn inside
    the frozen data limits so they never inflate the autoscale."""
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    lo = math.floor(math.log10(xlim[0] * ylim[0]))
    hi = math.ceil(math.log10(xlim[1] * ylim[1]))
    xs = np.geomspace(xlim[0], xlim[1], 64)
    for e in range(lo, hi + 1):
        ys = 10.0**e / xs
        inside = (ys >= ylim[0]) & (ys <= ylim[1])
        if inside.any():
            ax.plot(xs[inside], ys[inside], color="0.85", linewidth=0.5, zorder=0)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)


def thin(front, rel=0.03):
    """Legibility filter for display: drop frontier points that improve time
    by less than `rel` over the previous kept point, always keeping the first
    and last (the frontier's extent)."""
    if len(front) <= 2:
        return front
    kept = [front[0]]
    for p in front[1:-1]:
        if p[1] < kept[-1][1] * (1 - rel):
            kept.append(p)
    kept.append(front[-1])
    return kept




def duo_front(invs, fronts, o3ls_geom, lsqca_geom, pm_geom, ll_geom,
              dascot_fronts, taco_geom):
    """Two representative space-time frontiers, single column. The claim is the
    frontier's shape, which the median non-dominated point count quantifies
    over the whole suite, so two circuits spanning the size range suffice."""
    fig, axes = plt.subplots(1, 2, figsize=figsize("single-column",
                                                   scale_h=0.66))
    for ax, circ in zip(axes, DUO_PANELS):
        series = [("FLASQ floor", floor_front(invs[circ], False)),
                  ("Litinski", litinski_front(circ)),
                  ("O3LS", o3ls_front(circ, o3ls_geom)),
                  ("LSQCA", lsqca_front(circ, lsqca_geom)),
                  ("PureMagic", puremagic_front(circ, pm_geom)),
                  ("liblsqecc", liblsqecc_front(circ, ll_geom)),
                  ("DASCOT", dascot_fronts.get(circ)),
                  ("TACO", taco_front(circ, taco_geom)),
                  ("RushHour", fronts[circ])]
        for name, front in [(n, f) for n, f in series if f]:
            st = THEME[name]
            px, py = zip(*thin(front))
            if name == "RushHour":
                ax.plot(px, py, color=st["color"], linestyle=st["linestyle"],
                        linewidth=st.get("lw", 1.0), label=disp(name),
                        marker="o", markersize=2.2, zorder=4)
            else:
                ax.plot(px, py, color=st["color"], linestyle=st["linestyle"],
                        linewidth=st.get("lw", 1.0) * 0.85, label=disp(name),
                        marker=st["marker"] or None, markersize=2.0, zorder=2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        iso_guides(ax)
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelsize=5.5)
        label = circ.replace("_", r"\_") if plt.rcParams["text.usetex"] else circ
        ax.set_title(label, fontsize=6, loc="left", pad=2)
    axes[0].set_ylabel(r"$T_{\mathrm{success}}$ [s]", fontsize=6.5)
    for ax in axes:
        ax.set_xlabel(r"Physical qubits", fontsize=6, labelpad=1.5)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(n) for n in
             ["RushHour", "TACO", "DASCOT", "O3LS", "LSQCA", "PureMagic",
              "liblsqecc", "Litinski", "FLASQ floor"] if n in labels]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               frameon=False, fontsize=5.0, ncol=5, loc="outside lower center",
               columnspacing=0.5, handlelength=0.9, handletextpad=0.35,
               labelspacing=0.22)
    save(fig, "pareto-duo")








"""Short family labels for the per-family gap figure, keyed by the benchmark
name prefix before the `_n<width>` suffix."""
GAP_FAMILY_LABELS = {
    "vqe_real_amp": "VQE", "hhl": "HHL", "qaoa": "QAOA", "qft": "QFT",
    "qpeexact": "QPE", "heis1d": "Heis.", "ising1d": "Ising 1D",
    "ising2d": "Ising 2D", "hubbard1d": "Hubbard", "draper": "Draper",
    "rgmult": "Mult.", "cdkm": "CDKM", "modadd": "ModAdd",
}








def main():
    invs, fronts = load()
    o3ls_geom = load_o3ls()
    lsqca_geom = load_lsqca()
    taco_geom = load_taco()
    pm_geom = load_puremagic()
    dascot_fronts = load_dascot()
    dascot_logical = load_dascot_logical()
    ll_geom = load_liblsqecc()
    duo_front(invs, fronts, o3ls_geom, lsqca_geom, pm_geom, ll_geom, dascot_fronts, taco_geom)


if __name__ == "__main__":
    main()


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def exchange_rates():
    """Per design: (tiles per qubit, logical steps per dependency depth),
    geomean over the benchmark suite, each design at its published
    canonical configuration. Litinski contributes all three of its
    architectures."""
    ref = {}
    for r in rows("rushhour", "base"):
        ref[r["circuit"]] = (float(r["circuit_qubits"]),
                             float(r["meas_depth"]))

    pts = defaultdict(list)
    for r in rows("lsqca"):
        if (r["design"] == "point" and r.get("n_banks", "1") == "1"
                and r["n_factories"] == "1"
                and r["circuit"] in ref):
            q, dep = ref[r["circuit"]]
            pts["LSQCA"].append((float(r["space"]) / q,
                                 float(r["timesteps"]) / dep))
    for r in rows("litinski"):
        if r["circuit"] in ref:
            q, dep = ref[r["circuit"]]
            pts[f"Litinski/{r['architecture']}"].append(
                (float(r["tiles"]) / q, float(r["time_steps"]) / dep))
    for r in rows("taco"):
        selected = (r["k"] == "1" and r["d"] == "5"
                    and r["producers_per_block"] == "1")
        if r["circuit"] in ref and selected:
            q, dep = ref[r["circuit"]]
            tiles = 1.5 * float(r["n"]) + 4.0 + float(r["factory_tiles"])
            steps = float(r["fair_cycles"]) / 5.0
            pts["TACO"].append((tiles / q, steps / dep))
    o3_best = {}
    for r in rows("o3ls"):
        if r["circuit"] in ref and float(r["tiles"]) > 0:
            vol = float(r["tiles"]) * float(r["time_steps"])
            if (r["circuit"] not in o3_best
                    or vol < o3_best[r["circuit"]][0]):
                o3_best[r["circuit"]] = (vol, r)
    for _, r in o3_best.values():
        q, dep = ref[r["circuit"]]
        pts["O3LS"].append((float(r["tiles"]) / q,
                            float(r["time_steps"]) / dep))
    pm_best = {}
    for r in rows("puremagic", PUREMAGIC_PUBLISHED_ARMS):
        if r["circuit"] in ref and r["mode"] == "puremagic":
            vol = float(r["n_patches"]) * float(r["timesteps"])
            if (r["circuit"] not in pm_best
                    or vol < pm_best[r["circuit"]][0]):
                pm_best[r["circuit"]] = (vol, r)
    for _, r in pm_best.values():
        q, dep = ref[r["circuit"]]
        pts["PureMagic"].append((float(r["n_patches"]) / q,
                                 float(r["timesteps"]) / dep))
    return {name: (geomean([a for a, _ in xs]), geomean([b for _, b in xs]))
            for name, xs in pts.items()}
