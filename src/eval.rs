//! Structured evaluation of a compiled artifact at one operating point.
//!
//! [`evaluate`] takes a logical circuit, its compiled physical program, a code
//! distance `d`, and a noise model, and returns the *achieved* metrics of that
//! exact compiled program — schedule, footprint, space-time volume, and the
//! FLASQ [failure model][crate::ler] — as one [`Evaluation`]. The FLASQ
//! space-time *floor* is a separate harness (see [`crate::flasq`] and the
//! `flasq_sweep` example); it is not embedded here.
//!
//! The program is certified first ([`crate::ir::certify`]); a program that does
//! not realize its circuit is rejected rather than scored.
//!
//! Two groups of fields. Everything above [`Evaluation::ler`] is recovered from
//! `(circuit, ops)` by replay alone and is identical at every distance and
//! noise model. `ler` and `clock` are where `d` and the noise model enter:
//! error accumulation and the reaction-time floor. The footprint and volume
//! never move with `d`.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ir::certify::{certify, CertificationError};
use crate::ir::circuit::Circuit;
use crate::ir::dag::Operation;
use crate::ir::physical::PhysicalOp;
use crate::ir::state::Rigor;
use crate::ler::{
    collect_exposure, ler_from_exposure, measurement_depth_bound, peak_merge_concurrency, Exposure,
    LEREstimate, NoiseParams,
};

#[derive(Debug, Error)]
pub enum EvalError {
    #[error("certification failed: {0}")]
    Certify(#[from] CertificationError),
    #[error("exposure replay failed: {0}")]
    Exposure(String),
}

/// Complete evaluation of one compiled artifact at a given `(d, noise)` — the
/// achieved resource use of the *exact compiled program*. The FLASQ space-time
/// floor is a separate concern (see [`crate::flasq`] and the `flasq_sweep`
/// harness); this struct does not embed it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Evaluation {
    /// The operating point this evaluation is for: `ler` and `clock` are relative
    /// to it.
    pub d: u32,
    pub noise: NoiseParams,
    /// Live logical qubits (declared-but-unused qubits eliminated).
    pub circuit_qubits: u32,
    /// Lower bounds fixed by the circuit alone, independent of layout/routing.
    pub demand: Demand,
    /// Footprint the compile reserved and the occupied blocks within it.
    pub space: Space,
    /// Makespan against the circuit's scheduling floor.
    pub time: Time,
    /// Space-time volume, reserved and occupied.
    pub volume: Volume,
    /// Physical-op histogram.
    pub ops: OpCounts,
    /// Per-shot failure budget and time-to-solution under the noise model.
    pub ler: LEREstimate,
    /// Logical-timestep to wall-clock bridge through the reaction time.
    pub clock: Clock,
}

/// Lower bounds set by the circuit, independent of the compile.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Demand {
    /// ASAP makespan of the logical DAG (CNOT=2, T/S=1, Clifford=0): the
    /// schedule a compiler with free magic, unbounded routing, and no reshapes
    /// could reach with corridor CNOTs. Teleported CNOTs can undercut it.
    pub logical_floor: f64,
    /// T-depth on the critical chain — the reaction-time floor driver.
    pub meas_depth: u32,
    /// Antichain width of the merge DAG: the routing parallelism the circuit
    /// can use (peak concurrent corridor-consuming gates).
    pub peak_merge: u32,
    /// Magic states (T gates) consumed, `M`.
    pub magic_count: u64,
}

/// Footprint the compile used and the occupied blocks within it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Space {
    /// Lattice bounding box of the compiled program (rows, cols), in patches.
    pub bbox_n: u32,
    pub bbox_m: u32,
    /// Reserved footprint = `bbox_n * bbox_m`.
    pub bbox_patches: u32,
    /// Occupied tile-timesteps, by mechanism. `volume.active` is their sum.
    pub idle_blocks: f64,
    pub merge_blocks: f64,
    pub motion_blocks: f64,
    /// Cultivation tile-timesteps (kept out of the idle *error* budget — `p_mag`
    /// covers that — but it is occupied spacetime, so it counts toward volume).
    pub cult_blocks: f64,
}

/// Makespan against the circuit's scheduling floor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Time {
    /// Replayed ASAP makespan in logical timesteps.
    pub timespan: f64,
    /// `timespan / demand.logical_floor`. 1.0 is an optimal schedule under the
    /// logical gate durations; teleported CNOTs hold their operands for one
    /// round instead of the CNOT's two, so a chain-heavy circuit can land
    /// below 1.0. Exactly 1.0 when the circuit has no T/CNOT work.
    pub overhead: f64,
}

/// Space-time volume. The reaction time is real occupied spacetime — during a
/// reaction stall the patches sit running QEC — so `bbox` and `active` use the
/// reaction-aware makespan (`ler.timesteps = max(timespan, t_react·meas_depth)`).
/// `logical` keeps the un-stretched count for diagnostics. They coincide when the
/// circuit is not reaction-limited (`stretch == 1`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Volume {
    /// `bbox_patches * ler.timesteps` — reserved space-time, reaction-aware.
    pub bbox: f64,
    /// `idle·stretch + merge + motion + cultivation` — every occupied tile-timestep
    /// over the real (reaction-aware) makespan. The canonical occupied volume;
    /// directly comparable to FLASQ's `S = L·Q + V`.
    pub active: f64,
    /// `idle + merge + motion + cultivation` — occupied volume at the logical-op
    /// schedule, un-stretched: exactly the cells the per-timestep viz draws.
    /// `active` minus the reaction-stall idle.
    pub logical: f64,
}

/// Physical-op histogram. `MeasureY` is reserved one-per-T, so it has no column;
/// its volume still lands in `total` and the LER.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct OpCounts {
    pub total: usize,
    pub alloc: usize,
    pub reconfigure: usize,
    pub cnot: usize,
    pub tele_cnot: usize,
    pub bell_prep: usize,
    pub t: usize,
    pub cultivate: usize,
    pub s: usize,
    pub prepare_y: usize,
    pub rotate: usize,
    pub h: usize,
    pub x: usize,
    pub z: usize,
}

/// The reaction time bridges the circuit's logical-timestep makespan to wall
/// clock. It shrinks with `d` (each logical timestep spans more cycles), which
/// is why the time floor depends on `d` while the footprint and volume do not.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Clock {
    /// Reaction time in logical timesteps at this `d`: `t_react_s / (d * t_cyc_s)`.
    pub t_react_steps: f64,
    /// `demand.meas_depth * t_react_steps` — reaction-limited makespan floor in
    /// timesteps, independent of routing and footprint. (Wall-clock seconds per
    /// shot is `ler.wall_clock_s`, not duplicated here.)
    pub react_floor: f64,
}

/// Column names for [`Evaluation::write_csv_fields`], in order. A harness prepends
/// its own identity columns (compiler, circuit, chip, ...) and appends this.
pub const EVAL_CSV_HEADER: &str = "d,circuit_qubits,logical_floor,meas_depth,peak_merge,\
magic_count,bbox_n,bbox_m,bbox_patches,idle_blocks,merge_blocks,motion_blocks,cult_blocks,\
timespan,timesteps,overhead,stretch,vol_bbox,vol_active,vol_logical,ops_total,n_alloc,\
n_reconfigure,n_cnot,n_tele_cnot,n_bell_prep,n_t,n_cultivate,n_s,n_prepare_y,n_rotate,n_h,n_x,n_z,eps_idle,eps_merge,\
eps_motion,eps_react,eps_magic,eps_y,eps_total,p_success,wall_clock_s,t_success_s,t_react_steps,\
react_floor";

impl Evaluation {
    /// Write every evaluation field as one CSV record (no leading/trailing comma,
    /// no newline), in [`EVAL_CSV_HEADER`] order. Floats use scientific notation to
    /// keep precision across the wide dynamic range (`eps` to `t_success`).
    pub fn write_csv_fields(&self, out: &mut String) {
        use std::fmt::Write;
        let l = &self.ler;
        let _ = write!(
            out,
            "{},{},{:.6e},{},{},{},{},{},{},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},\
{:.6e},{:.6e},{:.6e},{:.6e},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},\
{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
            self.d,
            self.circuit_qubits,
            self.demand.logical_floor,
            self.demand.meas_depth,
            self.demand.peak_merge,
            self.demand.magic_count,
            self.space.bbox_n,
            self.space.bbox_m,
            self.space.bbox_patches,
            self.space.idle_blocks,
            self.space.merge_blocks,
            self.space.motion_blocks,
            self.space.cult_blocks,
            self.time.timespan,
            l.timesteps,
            self.time.overhead,
            l.stretch,
            self.volume.bbox,
            self.volume.active,
            self.volume.logical,
            self.ops.total,
            self.ops.alloc,
            self.ops.reconfigure,
            self.ops.cnot,
            self.ops.tele_cnot,
            self.ops.bell_prep,
            self.ops.t,
            self.ops.cultivate,
            self.ops.s,
            self.ops.prepare_y,
            self.ops.rotate,
            self.ops.h,
            self.ops.x,
            self.ops.z,
            l.eps_idle,
            l.eps_merge,
            l.eps_motion,
            l.eps_react,
            l.eps_magic,
            l.eps_y,
            l.eps_total(),
            l.p_success(),
            l.wall_clock_s,
            l.t_success_s(),
            self.clock.t_react_steps,
            self.clock.react_floor,
        );
    }
}

/// The distance-independent half of [`evaluate`]: certify the program and replay
/// it once to recover schedule, exposure, footprint, and op counts — everything
/// identical at every code distance. A caller scoring one artifact across many
/// `d` computes this once and calls [`PreparedEval::finish`] per distance.
#[derive(Debug, Clone)]
pub struct PreparedEval {
    circuit_qubits: u32,
    demand: Demand,
    space: Space,
    timespan: f64,
    overhead: f64,
    ops: OpCounts,
    /// merge + motion + cultivation blocks (fixed-duration, un-stretched).
    occupied: f64,
    /// idle + occupied (un-stretched occupied volume).
    logical_volume: f64,
    exposure: Exposure,
}

/// Certify `ops` realize `circuit`, then recover the distance-independent metrics
/// (see [`PreparedEval`]). Certification runs against the circuit as given; all
/// circuit-derived metrics use the dead-qubit-eliminated circuit. `rigor` selects
/// how much lattice-surgery discipline the replay enforces: this compiler's own
/// programs are held to [`Rigor::Boundary`]; programs lifted from external
/// routers (foreign orientation conventions) replay at [`Rigor::Structural`].
///
/// `cult_rounds` is the scheduling occupancy of a `CultivateMagic`, which is
/// distance-dependent ([`NoiseParams::cult_occupancy_rounds`]). A prepared
/// evaluation is therefore valid only for the distances of one occupancy
/// class: a `d` sweep prepares once per class
/// ([`NoiseParams::occupancy_classes`]) and calls [`PreparedEval::finish`]
/// for the distances of that class, against ops compiled at the same
/// occupancy.
pub fn prepare(
    circuit: &Circuit,
    ops: &[PhysicalOp],
    rigor: Rigor,
    react_unit: f64,
    cult_rounds: f64,
) -> Result<PreparedEval, EvalError> {
    let (lx, ly) = lattice_extent(ops);
    certify(ops, &circuit.to_dag(), lx, ly, rigor)?;

    let live = circuit.without_dead_qubits();
    let dag = live.to_dag();
    // Floor prices a CNOT at ONE round: the teleported realization advances a
    // dependent chain one round per gate (Bell prep hidden on idle cells), so
    // the DAG duration of 2 (the corridor cost the router plans with) is
    // beatable and would let `overhead` dip below 1.
    let logical_floor = dag.timespan_by(|op| match op {
        crate::ir::logical::LogicalOp::Cnot { .. } => 1.0,
        _ => op.duration(),
    });
    let meas_depth = measurement_depth_bound(&dag);
    let peak_merge = peak_merge_concurrency(&dag);

    let exposure = collect_exposure(ops, lx, ly, rigor, react_unit, cult_rounds)
        .map_err(EvalError::Exposure)?;
    // Magic states consumed = physical T ops; one per logical T in a realized
    // program, so the certified `exposure` count is the magic count.
    let magic_count = exposure.n_t as u64;

    let bbox_patches = (lx * ly) as u32;
    let timespan = exposure.timespan;
    let overhead = if logical_floor > 0.0 {
        timespan / logical_floor
    } else {
        1.0
    };
    let occupied = exposure.merge_blocks + exposure.motion_blocks + exposure.cult_blocks;
    let logical_volume = exposure.idle_blocks + occupied;

    Ok(PreparedEval {
        circuit_qubits: live.num_qubits(),
        demand: Demand {
            logical_floor,
            meas_depth,
            peak_merge,
            magic_count,
        },
        space: Space {
            bbox_n: lx as u32,
            bbox_m: ly as u32,
            bbox_patches,
            idle_blocks: exposure.idle_blocks,
            merge_blocks: exposure.merge_blocks,
            motion_blocks: exposure.motion_blocks,
            cult_blocks: exposure.cult_blocks,
        },
        timespan,
        overhead,
        ops: count_ops(ops),
        occupied,
        logical_volume,
        exposure,
    })
}

impl PreparedEval {
    /// Live logical qubits — distance-independent, so a caller can bound the
    /// rectangle sweep before pricing.
    pub fn circuit_qubits(&self) -> u32 {
        self.circuit_qubits
    }

    /// Circuit lower bounds (T-depth, magic count, peak merge, logical floor) —
    /// distance-independent.
    pub fn demand(&self) -> Demand {
        self.demand
    }

    /// Price the prepared program at `(d, noise)`: the LER failure budget, the
    /// reaction-aware volumes, and the reaction clock. Reaction stalls hold the
    /// footprint for `ler.timesteps` and stretch idle by `ler.stretch`;
    /// merge/motion/cultivation are fixed-duration and do not stretch.
    pub fn finish(&self, d: u32, noise: &NoiseParams) -> Evaluation {
        let ler = ler_from_exposure(&self.exposure, self.demand.meas_depth, d, noise);
        let bbox_volume = self.space.bbox_patches as f64 * ler.timesteps;
        let active_volume = self.exposure.idle_blocks * ler.stretch + self.occupied;
        let t_react_steps = noise.t_react_steps(d);
        Evaluation {
            d,
            noise: *noise,
            circuit_qubits: self.circuit_qubits,
            demand: self.demand,
            space: self.space,
            time: Time {
                timespan: self.timespan,
                overhead: self.overhead,
            },
            volume: Volume {
                bbox: bbox_volume,
                active: active_volume,
                logical: self.logical_volume,
            },
            ops: self.ops,
            ler,
            clock: Clock {
                t_react_steps,
                react_floor: self.demand.meas_depth as f64 * t_react_steps,
            },
        }
    }
}

/// Certify `ops` realize `circuit`, then evaluate the program at `(d, noise)`.
/// Convenience over [`prepare`] + [`PreparedEval::finish`] for a single `d`
/// (the replay prices cultivation at this distance's occupancy); sweep
/// callers should `prepare` once per occupancy class and `finish` per
/// distance.
pub fn evaluate(
    circuit: &Circuit,
    ops: &[PhysicalOp],
    d: u32,
    noise: &NoiseParams,
    rigor: Rigor,
) -> Result<Evaluation, EvalError> {
    Ok(prepare(
        circuit,
        ops,
        rigor,
        noise.t_react_s / noise.t_cyc_s,
        noise.cult_occupancy_rounds(d),
    )?
    .finish(d, noise))
}

/// Tight `(rows, cols)` bounding box over every op's operand patches — the
/// lattice extent the compiled program actually occupies, in patches.
pub fn lattice_extent(ops: &[PhysicalOp]) -> (usize, usize) {
    let mut max_x: i32 = -1;
    let mut max_y: i32 = -1;
    for op in ops {
        for p in op.operands() {
            if p.x > max_x {
                max_x = p.x;
            }
            if p.y > max_y {
                max_y = p.y;
            }
        }
    }
    ((max_x + 1).max(0) as usize, (max_y + 1).max(0) as usize)
}

fn count_ops(ops: &[PhysicalOp]) -> OpCounts {
    let mut c = OpCounts {
        total: ops.len(),
        ..Default::default()
    };
    for op in ops {
        match op {
            PhysicalOp::Alloc { .. } => c.alloc += 1,
            PhysicalOp::Reconfigure { .. } => c.reconfigure += 1,
            PhysicalOp::Cnot { .. } => c.cnot += 1,
            PhysicalOp::TeleCnot { .. } => c.tele_cnot += 1,
            PhysicalOp::BellPrep { .. } => c.bell_prep += 1,
            PhysicalOp::T { .. } => c.t += 1,
            PhysicalOp::CultivateMagic { .. } => c.cultivate += 1,
            PhysicalOp::S { .. } => c.s += 1,
            PhysicalOp::PrepareY { .. } => c.prepare_y += 1,
            PhysicalOp::Rotate { .. } => c.rotate += 1,
            PhysicalOp::H { .. } => c.h += 1,
            PhysicalOp::X { .. } => c.x += 1,
            PhysicalOp::Z { .. } => c.z += 1,
            PhysicalOp::Free { .. } | PhysicalOp::Move { .. } | PhysicalOp::MeasureY { .. } => {}
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::compile;
    use crate::ir::logical::{LogicalOp, LogicalQubit};

    fn sample() -> (Circuit, Vec<PhysicalOp>) {
        let mut c = Circuit::new(4);
        c.push(LogicalOp::h(LogicalQubit(0))).unwrap();
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
            .unwrap();
        c.push(LogicalOp::t(LogicalQubit(1))).unwrap();
        c.push(LogicalOp::cnot(LogicalQubit(1), LogicalQubit(2)))
            .unwrap();
        c.push(LogicalOp::t(LogicalQubit(2))).unwrap();
        let result = compile(&c, 3, 3).unwrap();
        (c, result)
    }

    #[test]
    fn csv_row_columns_match_header() {
        let (c, ops) = sample();
        let eval = evaluate(&c, &ops, 7, &NoiseParams::default(), Rigor::Boundary).unwrap();
        let mut row = String::new();
        eval.write_csv_fields(&mut row);
        let header_cols = EVAL_CSV_HEADER.split(',').count();
        let row_cols = row.split(',').count();
        assert_eq!(
            header_cols, row_cols,
            "header {header_cols} vs row {row_cols}"
        );
    }

    #[test]
    fn logical_volume_counts_every_occupied_cell() {
        // The sample has two T gates → two cultivations, plus CNOT merges and the
        // idle-held data patches. Everything occupied is in `logical` (un-stretched).
        let (c, ops) = sample();
        let noise = NoiseParams::default();
        let eval = evaluate(&c, &ops, 7, &noise, Rigor::Boundary).unwrap();
        let s = &eval.space;

        // `logical` is exactly the sum of every mechanism, cultivation included.
        let sum = s.idle_blocks + s.merge_blocks + s.motion_blocks + s.cult_blocks;
        assert!((eval.volume.logical - sum).abs() < 1e-9);

        // Cultivation is in the volume, at this distance's occupancy per magic state.
        assert!(s.cult_blocks > 0.0);
        assert_eq!(
            s.cult_blocks,
            noise.cult_occupancy_rounds(7) * eval.demand.magic_count as f64
        );
        assert_eq!(eval.ops.cultivate as u64, eval.demand.magic_count);

        // Y-state spacetime (PrepareY / MeasureY) is folded into `idle`, so the
        // merge+motion+cult terms alone never account for the whole occupancy.
        assert!(s.idle_blocks > 0.0);
        assert!(eval.volume.logical > s.merge_blocks + s.motion_blocks + s.cult_blocks);
    }

    #[test]
    fn active_volume_is_reaction_aware() {
        // `active` charges the reaction stall as occupied spacetime (idle stretches);
        // `logical` does not. They coincide iff the circuit is not reaction-limited.
        let (c, ops) = sample();
        let eval = evaluate(&c, &ops, 7, &NoiseParams::default(), Rigor::Boundary).unwrap();
        let s = &eval.space;

        let occupied = s.merge_blocks + s.motion_blocks + s.cult_blocks;
        let active = s.idle_blocks * eval.ler.stretch + occupied;
        assert!((eval.volume.active - active).abs() < 1e-9);
        assert!(eval.volume.active >= eval.volume.logical - 1e-9);
        // bbox is held for the real (reaction-aware) makespan.
        assert!(
            (eval.volume.bbox - eval.space.bbox_patches as f64 * eval.ler.timesteps).abs() < 1e-6
        );
        if (eval.ler.stretch - 1.0).abs() < 1e-9 {
            assert_eq!(eval.volume.active, eval.volume.logical);
        }
    }

    #[test]
    fn clock_react_floor_is_meas_depth_times_react_steps() {
        let (c, ops) = sample();
        let d = 9;
        let noise = NoiseParams::default();
        let eval = evaluate(&c, &ops, d, &noise, Rigor::Boundary).unwrap();
        let expect = eval.demand.meas_depth as f64 * noise.t_react_steps(d);
        assert_eq!(eval.clock.react_floor, expect);
    }

    #[test]
    fn rejects_program_that_does_not_realize_circuit() {
        // A non-empty circuit with an empty program: the lifted projection is
        // empty where the logical circuit has gates, so certification fails.
        let mut c = Circuit::new(2);
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
            .unwrap();
        let err = evaluate(&c, &[], 5, &NoiseParams::default(), Rigor::Boundary).unwrap_err();
        assert!(matches!(err, EvalError::Certify(_)));
    }
}
