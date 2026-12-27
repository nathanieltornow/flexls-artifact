//! FLASQ-style failure-probability model for compiled slide programs.
//!
//! Estimates the per-shot logical failure probability and expected
//! time-to-success of a compiled physical program, following the FLASQ cost
//! model of Huggins et al. 2025 (arXiv:2511.08508). Each error mechanism
//! gets an [`Exposure`] in blocks (1 block = one tile for one logical
//! timestep = `d` QEC cycles); per-block rates come from the surface-code
//! scaling law `p_cyc = c_cyc · (p_th / p_phys)^(-(d+1)/2)`; the budgets
//! combine as a first-order union bound.
//!
//! No double counting: a tile is charged exactly one of idle / merge /
//! motion at any instant. Corridor tiles are empty between merges (never
//! idle-charged). A Reconfigure mover swaps idle for motion during the
//! tick. `CultivateMagic` durations are excluded from idle entirely
//! (`p_mag` is the end-to-end cultivated-state error).

use std::collections::HashMap;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::ir::dag::{Dag, Operation};
use crate::ir::logical::LogicalOp;
use crate::ir::physical::{PhysicalOp, PhysicalQubit};
use crate::ir::state::{LatticeState, Rigor};

/// Cultivation pricing per code distance, derived offline from the FLASQ
/// reference cultivation simulations (`tools/derive_cultivation_table.py`;
/// data provenance in `benchmarks/data-static/README.md`). Valid for the
/// paper operating point `p_phys = 1e-3`, per-T target `p_cult <= 1e-6`.
struct CultTable {
    /// `(d, vcult_factor, p_mag, occupancy_rounds)` per tabulated odd `d`.
    rows: Vec<(u32, f64, f64, f64)>,
    /// Expected cultivation volume per kept T state in physical qubit-cycles,
    /// reconstructed from the first row — prices distances outside the
    /// tabulated range by the same `v / (2*(d+1)^2 * d)` law.
    expected_volume: f64,
}

impl CultTable {
    fn get() -> &'static CultTable {
        static TABLE: OnceLock<CultTable> = OnceLock::new();
        TABLE.get_or_init(|| {
            let rows: Vec<(u32, f64, f64, f64)> = include_str!("data/cultivation_table.tsv")
                .lines()
                .filter(|l| !l.starts_with('#') && !l.starts_with('d'))
                .map(|l| {
                    let mut f = l.split('\t');
                    let mut next = || f.next().expect("cultivation table column");
                    (
                        next().parse().expect("cultivation table d"),
                        next().parse().expect("cultivation table vcult_factor"),
                        next().parse().expect("cultivation table p_mag"),
                        next().parse().expect("cultivation table occupancy"),
                    )
                })
                .collect();
            let (d0, vf0, _, _) = rows[0];
            CultTable {
                expected_volume: vf0 * (2 * (d0 + 1) * (d0 + 1) * d0) as f64,
                rows,
            }
        })
    }

    fn row(&self, d: u32) -> Option<&(u32, f64, f64, f64)> {
        self.rows.iter().find(|r| r.0 == d)
    }

    fn vcult_factor(&self, d: u32) -> f64 {
        match self.row(d) {
            Some(&(_, vf, _, _)) => vf,
            None => self.expected_volume / (2 * (d + 1) * (d + 1) * d) as f64,
        }
    }

    fn p_mag(&self, d: u32) -> f64 {
        match self.row(d) {
            Some(&(_, _, p, _)) => p,
            None => self.rows[0].2,
        }
    }

    fn occupancy_rounds(&self, d: u32) -> f64 {
        match self.row(d) {
            Some(&(_, _, _, occ)) => occ,
            None => (self.vcult_factor(d) + 0.5).floor().max(2.0),
        }
    }
}

/// Physical noise and timing parameters. FLASQ defaults where given.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NoiseParams {
    /// Physical error per gate.
    pub p_phys: f64,
    /// End-to-end error of one cultivated T state — read only under
    /// `legacy_cultivation`; otherwise [`NoiseParams::p_mag`] serves the
    /// data-driven value.
    pub p_mag: f64,
    /// Error of one prepared |Y> state.
    pub p_y: f64,
    /// Surface-code threshold.
    pub p_th: f64,
    /// Per-cycle prefactor (FLASQ Eq. 1).
    pub c_cyc: f64,
    /// Seconds per QEC cycle.
    pub t_cyc_s: f64,
    /// Seconds per reaction (measurement -> classical -> conditional correction).
    pub t_react_s: f64,
    /// Additional physical error a patch experiences while sliding.
    pub p_move: f64,
    /// Merge-mechanism multiplier on the idle rate.
    pub kappa_merge: f64,
    /// Fixed cultivation pricing — `v_cult = 2.0` blocks, the `p_mag` field,
    /// 2-round scheduling occupancy — instead of the distance-dependent
    /// table derived from the FLASQ reference cultivation data.
    #[serde(default)]
    pub legacy_cultivation: bool,
}

impl Default for NoiseParams {
    fn default() -> Self {
        Self {
            p_phys: 1e-3,
            p_mag: 1e-6,
            p_y: 0.0,
            p_th: 0.01,
            c_cyc: 0.03,
            t_cyc_s: 1e-6,
            t_react_s: 10e-6,
            p_move: 0.0,
            kappa_merge: 1.0,
            legacy_cultivation: false,
        }
    }
}

/// Fixed scheduling occupancy for `CultivateMagic`, overriding the
/// table-derived value while volume and error accounting stay table-driven:
/// the matched-treatment sensitivity arm, which grants our schedules the
/// same free magic-state service that re-priced baselines implicitly get.
/// Set `RUSHHOUR_CULT_OCCUPANCY` (e.g. `2`); read once per process.
pub fn cult_occupancy_override() -> Option<f64> {
    static OVERRIDE: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("RUSHHOUR_CULT_OCCUPANCY")
            .ok()
            .and_then(|v| v.parse().ok())
    })
}

impl NoiseParams {
    /// Per-tile per-cycle logical error rate at distance `d` (FLASQ Eq. 1-2).
    pub fn p_cyc(&self, d: u32, extra_p_phys: f64) -> f64 {
        let lam = self.p_th / (self.p_phys + extra_p_phys);
        self.c_cyc * lam.powf(-((d + 1) as f64) / 2.0)
    }

    /// Reaction time in logical timesteps at distance `d`.
    pub fn t_react_steps(&self, d: u32) -> f64 {
        self.t_react_s / (d as f64 * self.t_cyc_s)
    }

    /// Wall-clock seconds for one shot: `W = t_cyc * d * L` (FLASQ Eq. D6),
    /// where `L` is the makespan in logical timesteps.
    pub fn wall_clock_s(&self, d: u32, l: f64) -> f64 {
        self.t_cyc_s * d as f64 * l
    }

    /// Expected cultivation spacetime per T state at distance `d`, in blocks —
    /// FLASQ's `vcult_factor`: the simulated cultivation volume
    /// `v(p_phys, p_cult)` divided by the block size `2*(d+1)^2 * d`. The
    /// single source of truth for cultivation block cost; the per-T volume
    /// [`crate::flasq::v_t`] and the `S_cliff` peel build on it. Data-driven
    /// (see `src/data/cultivation_table.tsv`); the fixed legacy value is 2.0.
    pub fn v_cult(&self, d: u32) -> f64 {
        if self.legacy_cultivation {
            2.0
        } else {
            CultTable::get().vcult_factor(d)
        }
    }

    /// End-to-end error of one cultivated T state at distance `d` — the
    /// `p_cult` of the cultivation configuration behind [`Self::v_cult`]
    /// (2x the S-state best estimate, Gidney-Jones-Shutty Assumption 1).
    /// Legacy mode returns the fixed `p_mag` field.
    pub fn p_mag(&self, d: u32) -> f64 {
        if self.legacy_cultivation {
            self.p_mag
        } else {
            CultTable::get().p_mag(d)
        }
    }

    /// Whether cultivation is defined at distance `d`.
    ///
    /// (See also [`cult_occupancy_override`], the matched-treatment arm.) The cultivation
    /// protocol grows a state at `d1 = 5` and hands it to the consumer patch,
    /// so a consumer below `d = 5` cannot host it; pricing there would
    /// extrapolate the volume law past its validity. Distances below the
    /// bound are infeasible for any circuit that consumes magic states
    /// (legacy mode keeps the old fixed pricing everywhere).
    pub fn cult_defined(&self, d: u32) -> bool {
        self.legacy_cultivation || d >= 5
    }

    /// Scheduling occupancy of one `CultivateMagic` at distance `d`, in
    /// logical timesteps: [`Self::v_cult`] rounded half-up, never below 2.
    /// Volume and error accounting keep the exact `v_cult`; only the
    /// schedule quantizes.
    pub fn cult_occupancy_rounds(&self, d: u32) -> f64 {
        if let Some(rounds) = cult_occupancy_override() {
            return rounds;
        }
        if self.legacy_cultivation {
            2.0
        } else {
            CultTable::get().occupancy_rounds(d)
        }
    }

    /// Cultivation occupancy classes over the odd distances in
    /// `d_min..=d_max`: maximal runs of consecutive `d` sharing one
    /// [`Self::cult_occupancy_rounds`] value, as `(rounds, [d...])` in
    /// ascending `d`. A distance sweep compiles once per class (the schedule
    /// depends on the occupancy) and prices each `d` against the schedule of
    /// its class. At the paper operating point (`p_phys = 1e-3`, target
    /// `p_cult <= 1e-6`) the classes over `d = 3..=21` are
    /// `159 (d=3), 43 (d=5), 17 (d=7), 9 (d=9), 5 (d=11), 3 (d=13),
    /// 2 (d>=15)`; legacy mode is the single class `2.0`.
    pub fn occupancy_classes(&self, d_min: u32, d_max: u32) -> Vec<(f64, Vec<u32>)> {
        let mut classes: Vec<(f64, Vec<u32>)> = Vec::new();
        let mut d = d_min | 1;
        while d <= d_max {
            let rounds = self.cult_occupancy_rounds(d);
            match classes.last_mut() {
                Some((r, ds)) if *r == rounds => ds.push(d),
                _ => classes.push((rounds, vec![d])),
            }
            d += 2;
        }
        classes
    }
}

/// Turn a first-order expected-error budget `eps` and a one-shot wall-clock time
/// into `(P_success, T_success)` — FLASQ Eqs. D8 and D9, the single convention
/// shared by the achieved ([`LEREstimate`]) and floor
/// ([`crate::flasq::success_estimate`]) estimators:
///
/// - `P_success = exp(-eps)`           (D8)
/// - `T_success = W / P_success`       (D9), `inf` if `P_success` underflows to 0.
pub fn success_from_eps(eps: f64, wall_clock_s: f64) -> (f64, f64) {
    let p_success = (-eps).exp();
    let t_success_s = if p_success > 0.0 {
        wall_clock_s / p_success
    } else {
        f64::INFINITY
    };
    (p_success, t_success_s)
}

/// Block-volume exposure of a physical program, by error mechanism.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Exposure {
    /// ASAP makespan in logical timesteps.
    pub timespan: f64,
    /// Occupied tile-timesteps (excludes motion ticks + cultivation).
    pub idle_blocks: f64,
    /// Corridor path tile-timesteps of CNOT / T / S / Move.
    pub merge_blocks: f64,
    /// Mover tile-ticks of Reconfigure.
    pub motion_blocks: f64,
    /// Cultivation tile-timesteps (`CultivateMagic` patch held for its rounds).
    /// Kept separate from `idle` because cultivation error is end-to-end (`p_mag`),
    /// not per-block — but it is occupied spacetime, so it counts toward volume.
    pub cult_blocks: f64,
    /// Number of T gates (= magic states consumed).
    pub n_t: u32,
    pub n_cultivate: u32,
    pub n_prepare_y: u32,
    /// Reaction-exact makespans at odd code distances 1..=25 (index
    /// `(d-1)/2`): the ASAP critical path re-run with `react_unit / d`
    /// extra timesteps on every dependency leaving a T merge's target or
    /// magic patch, plus the trailing decode of the final T. The
    /// `max(timespan, t_react * meas_depth)` floor is a lower bound of
    /// this; paths mixing op durations with reaction hops exceed both.
    #[serde(default)]
    pub react_makespan: [f64; 13],
    /// `t_react_s / t_cyc_s` the profile was computed against; a pricing
    /// pass with different clock constants falls back to the depth bound.
    #[serde(default)]
    pub react_unit: f64,
}

/// Per-shot failure budget, by mechanism, plus derived shot economics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LEREstimate {
    pub exposure: Exposure,
    pub meas_depth: u32,
    /// `L = max(timespan, t_react * meas_depth)`.
    pub timesteps: f64,
    /// `timesteps / timespan`; > 1 iff reaction-limited.
    pub stretch: f64,
    pub eps_idle: f64,
    pub eps_merge: f64,
    pub eps_motion: f64,
    pub eps_react: f64,
    pub eps_magic: f64,
    pub eps_y: f64,
    /// `W = t_cyc_s * d * L`, one shot.
    pub wall_clock_s: f64,
}

impl LEREstimate {
    /// First-order union bound on the per-shot failure probability.
    pub fn eps_total(&self) -> f64 {
        self.eps_idle
            + self.eps_merge
            + self.eps_motion
            + self.eps_react
            + self.eps_magic
            + self.eps_y
    }

    /// Per-shot success probability (FLASQ Eq. D8).
    pub fn p_success(&self) -> f64 {
        success_from_eps(self.eps_total(), self.wall_clock_s).0
    }

    pub fn p_fail(&self) -> f64 {
        1.0 - self.p_success()
    }

    /// Expected wall-clock seconds to one good shot (FLASQ Eq. D9).
    /// `inf` when the budget rounds the success probability to zero.
    pub fn t_success_s(&self) -> f64 {
        success_from_eps(self.eps_total(), self.wall_clock_s).1
    }
}

/// Weighted longest path of the logical DAG; T gates weigh 1, all else 0.
pub fn measurement_depth_bound(circuit: &Dag<LogicalOp>) -> u32 {
    if circuit.is_empty() {
        return 0;
    }
    let mut depth = vec![0u32; circuit.len()];
    let mut best = 0u32;
    for node in circuit.topo() {
        let mut at: u32 = node.preds.iter().map(|&p| depth[p]).max().unwrap_or(0);
        if matches!(node.op, LogicalOp::T { .. }) {
            at += 1;
        }
        depth[node.idx] = at;
        if at > best {
            best = at;
        }
    }
    best
}

/// Peak number of corridor-consuming merge gates that overlap in time under the
/// ASAP schedule of the logical DAG.
///
/// A *merge* is a gate that routes a corridor through the free space: `Cnot`
/// (data-data lattice surgery) and `T`/`S` (magic / |Y⟩ ancilla merge). `H`/`X`/`Z`
/// stay in place and consume no corridor, so they are not counted. Each merge
/// occupies the interval `[start, start + duration)`, where `start` is the gate's
/// longest-path ASAP start (same clock as [`Dag::timespan`]); the return value is
/// the maximum number of such intervals live at any instant — the antichain width
/// of concurrent merges.
///
/// This is the circuit's peak demand for disjoint routing lanes. The density dial
/// `rho` controls how many lanes the layout provides (its empty slots), so this is
/// the natural predictor for the spacing at which routing capacity saturates
/// demand.
pub fn peak_merge_concurrency(circuit: &Dag<LogicalOp>) -> u32 {
    if circuit.is_empty() {
        return 0;
    }
    let is_merge = |op: &LogicalOp| {
        matches!(
            op,
            LogicalOp::Cnot { .. } | LogicalOp::T { .. } | LogicalOp::S { .. }
        )
    };
    // ASAP start of every node by longest path over predecessor end-times.
    let mut end = vec![0.0f64; circuit.len()];
    // (start, +1) / (end, -1) sweep-line events for merge gates only.
    let mut events: Vec<(f64, i32)> = Vec::new();
    for node in circuit.topo() {
        let start = node.preds.iter().map(|&p| end[p]).fold(0.0f64, f64::max);
        let finish = start + node.op.duration();
        end[node.idx] = finish;
        if is_merge(&node.op) && finish > start {
            events.push((start, 1));
            events.push((finish, -1));
        }
    }
    // Process ends before starts at the same instant so back-to-back merges on the
    // same lane don't count as overlapping (half-open intervals).
    events.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
    let mut live = 0i32;
    let mut peak = 0i32;
    for (_, delta) in events {
        live += delta;
        if live > peak {
            peak = live;
        }
    }
    peak as u32
}

/// Replay `ops` and accumulate per-mechanism block volumes (ASAP schedule).
///
/// Mirrors [`LatticeState`]'s ASAP schedule (so the replay also re-validates
/// the program) while tracking, per tile, the interval during which it
/// holds a logical state. `cult_rounds` is the scheduling occupancy of a
/// `CultivateMagic` — pass the value the program was compiled for
/// ([`NoiseParams::cult_occupancy_rounds`]) so the replayed schedule matches
/// the compiled one.
pub fn collect_exposure(
    ops: &[PhysicalOp],
    lattice_n: usize,
    lattice_m: usize,
    rigor: Rigor,
    react_unit: f64,
    cult_rounds: f64,
) -> Result<Exposure, String> {
    let mut state = LatticeState::with_rigor_cult(lattice_n, lattice_m, rigor, cult_rounds)
        .map_err(|e| e.to_string())?;
    let mut occupied_since: HashMap<PhysicalQubit, f64> = HashMap::new();
    // Parallel per-patch clocks with reaction latency injected, one per odd
    // code distance: dependents of a T's target or magic patch wait an extra
    // `react_unit / d` timesteps for the decoded outcome.
    let tr: [f64; 13] = std::array::from_fn(|j| react_unit / (2 * j + 1) as f64);
    let mut react_free: HashMap<PhysicalQubit, [f64; 13]> = HashMap::new();
    let mut react_makespan = [0.0f64; 13];
    // Prepared-but-unconsumed states: (ASAP prep end, prep idle volume to charge on materialize).
    let mut pending_prep: HashMap<PhysicalQubit, (f64, f64)> = HashMap::new();
    let mut idle = 0.0f64;
    let mut merge = 0.0f64;
    let mut motion = 0.0f64;
    let mut cult = 0.0f64;
    let mut n_t = 0u32;
    let mut n_cultivate = 0u32;
    let mut n_prepare_y = 0u32;

    for op in ops {
        // Compute (start, end) before applying — we need free_time as it
        // stands before this op.
        let operands = op.operands();
        let start = operands
            .iter()
            .map(|p| state.free_time(*p))
            .fold(0.0f64, f64::max);
        let end = start + op.duration_with(cult_rounds);
        {
            let mut end_r = [0.0f64; 13];
            for j in 0..13 {
                let start_r = operands
                    .iter()
                    .map(|p| react_free.get(p).map_or(0.0, |a| a[j]))
                    .fold(0.0f64, f64::max)
                    .max(start);
                end_r[j] = start_r + op.duration_with(cult_rounds);
            }
            let reacting = match op {
                PhysicalOp::T { target, magic, .. } => Some((*target, *magic)),
                _ => None,
            };
            for p in &operands {
                let slot = react_free.entry(*p).or_insert([0.0; 13]);
                let lag = matches!(reacting, Some((t, m)) if *p == t || *p == m);
                for j in 0..13 {
                    slot[j] = end_r[j] + if lag { tr[j] } else { 0.0 };
                }
            }
            for j in 0..13 {
                let tail = end_r[j] + if reacting.is_some() { tr[j] } else { 0.0 };
                react_makespan[j] = react_makespan[j].max(tail);
            }
        }
        state.apply(op).map_err(|e| e.to_string())?;
        match op {
            PhysicalOp::Alloc { patch, .. } => {
                occupied_since.insert(*patch, start);
            }
            PhysicalOp::Free { patch } => {
                materialize(&mut pending_prep, &mut occupied_since, &mut idle, *patch);
                vacate(&mut occupied_since, &mut idle, *patch, start);
            }
            PhysicalOp::CultivateMagic { patch } => {
                // p_mag covers cultivation end-to-end: no idle-charged rounds. The
                // patch is still occupied for the cultivation, so its spacetime
                // counts toward volume (just not toward the idle error budget).
                cult += op.duration_with(cult_rounds);
                pending_prep.insert(*patch, (end, 0.0));
                n_cultivate += 1;
            }
            PhysicalOp::PrepareY { patch } => {
                // The prep rounds are idle volume (FLASQ Y-basis-init).
                pending_prep.insert(*patch, (end, op.duration_with(cult_rounds)));
                n_prepare_y += 1;
            }
            PhysicalOp::Move { source, dest, path } => {
                merge += path.len() as f64 * op.duration_with(cult_rounds);
                occupied_since.insert(*dest, start);
                materialize(&mut pending_prep, &mut occupied_since, &mut idle, *source);
                vacate(&mut occupied_since, &mut idle, *source, end);
            }
            PhysicalOp::Rotate { .. } => {
                // The via cell hosts surgery activity for the rotation; the
                // patch itself stays idle-charged through `occupied_since`.
                merge += op.duration_with(cult_rounds);
            }
            PhysicalOp::BellPrep { a, b, path, .. } => {
                // The strip interior hosts the split round; each half's cell
                // is occupied from the prep on, its prep round charged as
                // idle volume when the half materializes.
                merge += path.len() as f64 * op.duration_with(cult_rounds);
                pending_prep.insert(*a, (end, op.duration_with(cult_rounds)));
                pending_prep.insert(*b, (end, op.duration_with(cult_rounds)));
            }
            PhysicalOp::TeleCnot {
                ctrl_half,
                tgt_half,
                ctrl_path,
                tgt_path,
                ..
            } => {
                merge += (ctrl_path.len() + tgt_path.len()) as f64 * op.duration_with(cult_rounds);
                consume(
                    &mut pending_prep,
                    &mut occupied_since,
                    &mut idle,
                    *ctrl_half,
                    start,
                    end,
                );
                consume(
                    &mut pending_prep,
                    &mut occupied_since,
                    &mut idle,
                    *tgt_half,
                    start,
                    end,
                );
            }
            PhysicalOp::Cnot { path, .. } => {
                merge += path.len() as f64 * op.duration_with(cult_rounds);
            }
            PhysicalOp::T { magic, path, .. } => {
                merge += path.len() as f64 * op.duration_with(cult_rounds);
                consume(
                    &mut pending_prep,
                    &mut occupied_since,
                    &mut idle,
                    *magic,
                    start,
                    end,
                );
                n_t += 1;
            }
            PhysicalOp::S { y_patch, path, .. } => {
                merge += path.len() as f64 * op.duration_with(cult_rounds);
                consume(
                    &mut pending_prep,
                    &mut occupied_since,
                    &mut idle,
                    *y_patch,
                    start,
                    end,
                );
            }
            PhysicalOp::Reconfigure { moves } => {
                motion += moves.len() as f64 * op.duration_with(cult_rounds);
                let destinations: Vec<(PhysicalQubit, PhysicalQubit)> = moves
                    .iter()
                    .map(|&(src, d)| {
                        let (dx, dy) = d.offset();
                        (src, PhysicalQubit::new(src.x + dx, src.y + dy))
                    })
                    .collect();
                for (src, _) in &destinations {
                    materialize(&mut pending_prep, &mut occupied_since, &mut idle, *src);
                    vacate(&mut occupied_since, &mut idle, *src, start);
                }
                for (_, dest) in &destinations {
                    occupied_since.insert(*dest, end);
                }
            }
            PhysicalOp::MeasureY { .. } => {
                // The correction holds its (consumed) magic patch for the
                // measurement; charge that reserved patch-time as idle volume.
                idle += op.duration_with(cult_rounds);
            }
            PhysicalOp::H { .. } | PhysicalOp::X { .. } | PhysicalOp::Z { .. } => {
                // Zero duration, no occupancy change.
            }
        }
    }
    // Any prep never consumed: conservative ASAP charging.
    let leftover_patches: Vec<PhysicalQubit> = pending_prep.keys().copied().collect();
    for p in leftover_patches {
        materialize(&mut pending_prep, &mut occupied_since, &mut idle, p);
    }
    let final_time = state.timespan();
    let leftover_occ: Vec<PhysicalQubit> = occupied_since.keys().copied().collect();
    for p in leftover_occ {
        vacate(&mut occupied_since, &mut idle, p, final_time);
    }
    Ok(Exposure {
        timespan: final_time,
        idle_blocks: idle,
        merge_blocks: merge,
        motion_blocks: motion,
        cult_blocks: cult,
        n_t,
        n_cultivate,
        n_prepare_y,
        react_makespan,
        react_unit,
    })
}

fn vacate(
    occupied: &mut HashMap<PhysicalQubit, f64>,
    idle: &mut f64,
    patch: PhysicalQubit,
    at: f64,
) {
    if let Some(since) = occupied.remove(&patch) {
        *idle += at - since;
    }
}

fn consume(
    pending: &mut HashMap<PhysicalQubit, (f64, f64)>,
    occupied: &mut HashMap<PhysicalQubit, f64>,
    idle: &mut f64,
    patch: PhysicalQubit,
    start: f64,
    end: f64,
) {
    if let Some((_, prep_idle)) = pending.remove(&patch) {
        *idle += (end - start) + prep_idle;
    } else {
        vacate(occupied, idle, patch, end);
    }
}

fn materialize(
    pending: &mut HashMap<PhysicalQubit, (f64, f64)>,
    occupied: &mut HashMap<PhysicalQubit, f64>,
    idle: &mut f64,
    patch: PhysicalQubit,
) {
    if let Some((asap_end, prep_idle)) = pending.remove(&patch) {
        *idle += prep_idle;
        occupied.insert(patch, asap_end);
    }
}

/// Turn measured exposure plus the reaction floor into a failure budget.
pub fn ler_from_exposure(
    exposure: &Exposure,
    meas_depth: u32,
    d: u32,
    noise: &NoiseParams,
) -> LEREstimate {
    let t_react = noise.t_react_steps(d);
    // The measured reaction-exact makespan supersedes the depth-bound floor
    // when the exposure was profiled under this pricing's clock constants.
    let unit = noise.t_react_s / noise.t_cyc_s;
    let exact = if d % 2 == 1 && d <= 25 && (unit - exposure.react_unit).abs() < 1e-9 {
        exposure.react_makespan[((d - 1) / 2) as usize]
    } else {
        0.0
    };
    let timesteps = exposure
        .timespan
        .max(t_react * meas_depth as f64)
        .max(exact);
    let stretch = if exposure.timespan > 0.0 {
        timesteps / exposure.timespan
    } else {
        1.0
    };
    let p_block = d as f64 * noise.p_cyc(d, 0.0);
    LEREstimate {
        exposure: *exposure,
        meas_depth,
        timesteps,
        stretch,
        eps_idle: p_block * exposure.idle_blocks * stretch,
        eps_merge: p_block * noise.kappa_merge * exposure.merge_blocks,
        eps_motion: d as f64 * noise.p_cyc(d, noise.p_move) * exposure.motion_blocks,
        eps_react: p_block * exposure.n_t as f64 * t_react,
        eps_magic: if exposure.n_t > 0 && !noise.cult_defined(d) {
            f64::INFINITY
        } else {
            noise.p_mag(d) * exposure.n_t as f64
        },
        eps_y: noise.p_y * exposure.n_prepare_y as f64,
        wall_clock_s: noise.wall_clock_s(d, timesteps),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::compile;
    use crate::ir::circuit::Circuit;
    use crate::ir::logical::{LogicalOp, LogicalQubit};

    #[test]
    fn measurement_depth_zero_for_no_t() {
        let mut c = Circuit::new(2);
        c.push(LogicalOp::h(LogicalQubit(0))).unwrap();
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
            .unwrap();
        assert_eq!(measurement_depth_bound(&c.to_dag()), 0);
    }

    #[test]
    fn measurement_depth_counts_chain_of_ts() {
        let mut c = Circuit::new(1);
        c.push(LogicalOp::t(LogicalQubit(0))).unwrap();
        c.push(LogicalOp::t(LogicalQubit(0))).unwrap();
        c.push(LogicalOp::t(LogicalQubit(0))).unwrap();
        assert_eq!(measurement_depth_bound(&c.to_dag()), 3);
    }

    #[test]
    fn measurement_depth_parallel_ts_are_one_step() {
        let mut c = Circuit::new(2);
        c.push(LogicalOp::t(LogicalQubit(0))).unwrap();
        c.push(LogicalOp::t(LogicalQubit(1))).unwrap();
        assert_eq!(measurement_depth_bound(&c.to_dag()), 1);
    }

    #[test]
    fn peak_merge_concurrency_counts_disjoint_simultaneous_merges() {
        // Three CNOTs on six independent qubits all start at t=0 → all overlap.
        let mut c = Circuit::new(6);
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
            .unwrap();
        c.push(LogicalOp::cnot(LogicalQubit(2), LogicalQubit(3)))
            .unwrap();
        c.push(LogicalOp::cnot(LogicalQubit(4), LogicalQubit(5)))
            .unwrap();
        assert_eq!(peak_merge_concurrency(&c.to_dag()), 3);
    }

    #[test]
    fn peak_merge_concurrency_serial_chain_is_one() {
        // A dependent chain on a shared qubit serializes: never more than one live.
        let mut c = Circuit::new(2);
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
            .unwrap();
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
            .unwrap();
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
            .unwrap();
        assert_eq!(peak_merge_concurrency(&c.to_dag()), 1);
    }

    #[test]
    fn peak_merge_concurrency_ignores_local_cliffords() {
        // H/X/Z route no corridor; only the two parallel T merges count.
        let mut c = Circuit::new(2);
        c.push(LogicalOp::h(LogicalQubit(0))).unwrap();
        c.push(LogicalOp::h(LogicalQubit(1))).unwrap();
        c.push(LogicalOp::t(LogicalQubit(0))).unwrap();
        c.push(LogicalOp::t(LogicalQubit(1))).unwrap();
        assert_eq!(peak_merge_concurrency(&c.to_dag()), 2);
    }

    #[test]
    fn peak_merge_concurrency_empty_is_zero() {
        let c = Circuit::new(3);
        assert_eq!(peak_merge_concurrency(&c.to_dag()), 0);
    }

    #[test]
    fn peak_merge_concurrency_overlap_across_unequal_durations() {
        // CNOT (dur 2) on q0,q1 starts at 0 and runs to t=2. A T (dur 1) on q2
        // starts at 0 too → both live in [0,1): peak 2. The CNOT then continues
        // alone to t=2.
        let mut c = Circuit::new(3);
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
            .unwrap();
        c.push(LogicalOp::t(LogicalQubit(2))).unwrap();
        assert_eq!(peak_merge_concurrency(&c.to_dag()), 2);
    }

    #[test]
    fn cultivation_table_matches_derived_values() {
        // Sanity anchors from the derivation at p_phys=1e-3, p_cult<=1e-6.
        let n = NoiseParams::default();
        assert!(n.v_cult(13) > 2.8 && n.v_cult(13) < 3.2, "{}", n.v_cult(13));
        assert!(n.v_cult(15) > 1.8 && n.v_cult(15) < 2.2, "{}", n.v_cult(15));
        assert!(n.p_mag(13) < 1e-6 && n.p_mag(13) > 0.0);
        assert_eq!(n.cult_occupancy_rounds(13), 3.0);
        assert_eq!(n.cult_occupancy_rounds(15), 2.0);
        // Occupancy never quantizes below 2 rounds.
        assert_eq!(n.cult_occupancy_rounds(21), 2.0);
        // Off-table distances follow the same expected-volume law.
        let v23 = n.v_cult(23);
        assert!(v23 > 0.0 && v23 < n.v_cult(21));
    }

    #[test]
    fn legacy_cultivation_reproduces_fixed_pricing() {
        let n = NoiseParams {
            legacy_cultivation: true,
            ..NoiseParams::default()
        };
        for d in (3..=21).step_by(2) {
            assert_eq!(n.v_cult(d), 2.0);
            assert_eq!(n.p_mag(d), 1e-6);
            assert_eq!(n.cult_occupancy_rounds(d), 2.0);
        }
        let classes = n.occupancy_classes(3, 21);
        assert_eq!(classes.len(), 1);
        assert_eq!(classes[0].0, 2.0);
    }

    #[test]
    fn occupancy_classes_partition_the_sweep() {
        let n = NoiseParams::default();
        let classes = n.occupancy_classes(3, 21);
        let ds: Vec<u32> = classes.iter().flat_map(|(_, ds)| ds.clone()).collect();
        assert_eq!(ds, (3..=21).step_by(2).collect::<Vec<u32>>());
        for (rounds, ds) in &classes {
            for d in ds {
                assert_eq!(n.cult_occupancy_rounds(*d), *rounds);
            }
        }
        assert_eq!(
            classes.iter().map(|(r, _)| *r).collect::<Vec<f64>>(),
            vec![159.0, 43.0, 17.0, 9.0, 5.0, 3.0, 2.0]
        );
    }

    #[test]
    fn p_cyc_decreases_with_d() {
        let n = NoiseParams::default();
        let p3 = n.p_cyc(3, 0.0);
        let p5 = n.p_cyc(5, 0.0);
        let p7 = n.p_cyc(7, 0.0);
        assert!(p3 > p5);
        assert!(p5 > p7);
    }

    #[test]
    fn collect_exposure_smoke() {
        let mut c = Circuit::new(4);
        c.push(LogicalOp::h(LogicalQubit(0))).unwrap();
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
            .unwrap();
        c.push(LogicalOp::t(LogicalQubit(1))).unwrap();
        let result = compile(&c, 3, 3).unwrap();
        let (lx, ly) = crate::eval::lattice_extent(&result);
        let exposure = collect_exposure(&result, lx, ly, Rigor::Boundary, 10.0, 2.0).unwrap();
        assert_eq!(exposure.n_t, 1);
        assert_eq!(exposure.n_cultivate, 1);
        assert!(exposure.timespan > 0.0);
        // Some merge volume for the CNOT path.
        assert!(exposure.merge_blocks > 0.0);
    }

    #[test]
    fn ler_estimate_smoke() {
        let mut c = Circuit::new(4);
        c.push(LogicalOp::t(LogicalQubit(0))).unwrap();
        let result = compile(&c, 3, 3).unwrap();
        let (lx, ly) = crate::eval::lattice_extent(&result);
        let exposure = collect_exposure(&result, lx, ly, Rigor::Boundary, 10.0, 2.0).unwrap();
        let est = ler_from_exposure(&exposure, 1, 5, &NoiseParams::default());
        assert!(est.eps_magic > 0.0);
        assert!(est.p_success() > 0.0 && est.p_success() <= 1.0);
        assert!(est.t_success_s() > 0.0);
        assert!(est.t_success_s().is_finite());
    }

    #[test]
    fn cultivation_undefined_below_d5_prices_t_circuits_infeasible() {
        let mut c = Circuit::new(4);
        c.push(LogicalOp::t(LogicalQubit(0))).unwrap();
        let result = compile(&c, 3, 3).unwrap();
        let (lx, ly) = crate::eval::lattice_extent(&result);
        let exposure = collect_exposure(&result, lx, ly, Rigor::Boundary, 10.0, 2.0).unwrap();
        let est = ler_from_exposure(&exposure, 1, 3, &NoiseParams::default());
        assert_eq!(est.p_success(), 0.0);
        let legacy = NoiseParams {
            legacy_cultivation: true,
            ..NoiseParams::default()
        };
        let est = ler_from_exposure(&exposure, 1, 3, &legacy);
        assert!(est.p_success() > 0.0);
    }

    #[test]
    fn exact_reaction_profile_supersedes_depth_bound() {
        // A profiled makespan larger than both the timespan and the depth
        // bound becomes the floor — but only under matching clock constants.
        let noise = NoiseParams::default(); // t_react/t_cyc = 10
        let mut exposure = Exposure {
            timespan: 100.0,
            ..Default::default()
        };
        exposure.react_unit = 10.0;
        exposure.react_makespan[(3 - 1) / 2] = 500.0;
        let est = ler_from_exposure(&exposure, 30, 3, &noise);
        assert_eq!(est.timesteps, 500.0);
        // Depth bound alone: 30 * 10/3 = 100 < 500, so the profile bound.
        exposure.react_unit = 7.0; // profiled under different constants
        let est = ler_from_exposure(&exposure, 60, 3, &noise);
        assert_eq!(est.timesteps, 200.0); // falls back to 60 * (10/3)
    }

    #[test]
    fn reaction_floor_stretches_timesteps() {
        // Empty circuit -> timespan tiny but meas_depth in a stretched scenario.
        let exposure = Exposure {
            react_makespan: [0.0; 13],
            react_unit: 0.0,
            timespan: 1.0,
            idle_blocks: 4.0,
            merge_blocks: 0.0,
            motion_blocks: 0.0,
            cult_blocks: 2.0,
            n_t: 1,
            n_cultivate: 1,
            n_prepare_y: 0,
        };
        let noise = NoiseParams::default();
        let est = ler_from_exposure(&exposure, 100, 3, &noise);
        // 100 T-chain * t_react_steps should dominate the timespan of 1.0.
        assert!(est.timesteps > exposure.timespan);
        assert!(est.stretch > 1.0);
    }
}
