//! Distance-sweep scoring shared by the frontier examples.
//!
//! Given a program — a [`Circuit`] and the [`PhysicalOp`]s that realize it — plus
//! a noise model, [`score_program`] prepares it once and prices it at every odd
//! `d` in the range, returning one flat, serializable [`SweepRow`] per `d`.
//!
//! This is the schema and scoring loop that `examples/rushhour_sweep` and
//! `examples/eval_artifacts` share: whoever produced the ops (a rushhour rectangle
//! compile, or an external DASCOT/SCMR artifact) only supplies the `circuit` name
//! and the `selector` label. Because the metrics come from the one
//! [`prepare`]/[`PreparedEval::finish`](crate::eval::PreparedEval::finish) scorer,
//! rushhour and baseline rows are column-identical and directly comparable.

use serde::Serialize;

use crate::eval::{prepare, EvalError};
use crate::ir::physical::PhysicalOp;
use crate::ir::state::Rigor;
use crate::ler::NoiseParams;
use crate::util::{fabric_qubits, min_chip};
use crate::Circuit;

/// One `(program, d)` operating point. Flat so `csv` + serde derive the header
/// from the field names.
#[derive(Debug, Clone, Serialize)]
pub struct SweepRow {
    pub circuit: String,
    pub circuit_qubits: u32,
    pub magic_count: u64, // M: total T gates
    pub meas_depth: u32,  // D: T-depth (critical chain) — the reaction-limited floor driver
    pub peak_merge: u32,  // antichain width of concurrent corridor gates (T/CNOT/S)
    pub selector: String, // rushhour: "data_n x data_m"; artifact: "s<seed>" or "-"
    pub d: u32,
    pub bbox_n: u32,
    pub bbox_m: u32,
    pub bbox_patches: u32,
    pub phys: u64,
    pub timespan: f64,
    pub timesteps: f64,
    pub overhead: f64, // timespan / DAG logical_floor (routing/reconfig schedule overhead)
    pub stretch: f64,
    // mechanism breakdown (occupied tile-timesteps by kind, and op counts).
    pub idle_blocks: f64,
    pub merge_blocks: f64,
    pub motion_blocks: f64,
    pub cult_blocks: f64,
    pub n_reconfigure: u64,
    pub n_cnot: u64,
    pub n_tele_cnot: u64,
    pub n_bell_prep: u64,
    pub n_rotate: u64,
    /// Wall-clock seconds to compile, certify, and score this program (shared
    /// by every `d` row of the same program; 0 for lifted external artifacts).
    pub compile_s: f64,
    pub active_volume: f64,
    pub bbox_volume: f64,
    pub eps_total: f64,
    pub p_success: f64,
    pub wall_clock_s: f64,
    pub t_success_s: f64,
}

/// Shared-line physical qubits for a `bbox_n × bbox_m` patch grid at distance `d`
/// — patches share one separator line, the grid is one `2*x*y - 1` fabric.
fn phys_qubits(bbox_n: u32, bbox_m: u32, d: u32) -> u64 {
    let (dx, dy) = min_chip(bbox_n.max(1), bbox_m.max(1), d).expect("valid patch grid");
    fabric_qubits(dx, dy).expect("non-empty fabric")
}

/// Price `(circuit, ops)` at every odd `d` in `d_min..=d_max`. `name` fills the
/// `circuit` column and `selector` labels the operating point (a rushhour
/// rectangle `NxM`, or an artifact seed `s<seed>`).
///
/// The replay-score is prepared once per cultivation occupancy class
/// ([`NoiseParams::occupancy_classes`]) — the `CultivateMagic` scheduling
/// occupancy is distance-dependent — and each `d` is priced against its
/// class's replay. A caller whose ops themselves depend on the occupancy
/// (a rushhour compile) passes a `d` range within one class and ops compiled
/// at that class's rounds; external artifacts are fixed programs, so the full
/// range with per-class re-replay is exact for them.
///
/// Errors from certification / replay are returned so the caller decides whether
/// they are fatal (a frontier sweep skips them; an artifact scorer logs them).
/// `rigor` selects the replay discipline: rushhour's own compiles score at
/// [`Rigor::Boundary`], lifted external artifacts at [`Rigor::Structural`].
#[allow(clippy::too_many_arguments)]
pub fn score_program(
    name: &str,
    selector: &str,
    circuit: &Circuit,
    ops: &[PhysicalOp],
    d_min: u32,
    d_max: u32,
    noise: &NoiseParams,
    rigor: Rigor,
) -> Result<Vec<SweepRow>, EvalError> {
    let mut rows = Vec::new();
    for (cult_rounds, ds) in noise.occupancy_classes(d_min, d_max) {
        let prep = prepare(
            circuit,
            ops,
            rigor,
            noise.t_react_s / noise.t_cyc_s,
            cult_rounds,
        )?;
        for d in ds {
            let e = prep.finish(d, noise);
            rows.push(SweepRow {
                circuit: name.to_string(),
                circuit_qubits: e.circuit_qubits,
                magic_count: e.demand.magic_count,
                meas_depth: e.demand.meas_depth,
                peak_merge: e.demand.peak_merge,
                selector: selector.to_string(),
                d,
                bbox_n: e.space.bbox_n,
                bbox_m: e.space.bbox_m,
                bbox_patches: e.space.bbox_patches,
                phys: phys_qubits(e.space.bbox_n, e.space.bbox_m, d),
                timespan: e.time.timespan,
                timesteps: e.ler.timesteps,
                overhead: e.time.overhead,
                stretch: e.ler.stretch,
                idle_blocks: e.space.idle_blocks,
                merge_blocks: e.space.merge_blocks,
                motion_blocks: e.space.motion_blocks,
                cult_blocks: e.space.cult_blocks,
                n_reconfigure: e.ops.reconfigure as u64,
                n_cnot: e.ops.cnot as u64,
                n_tele_cnot: e.ops.tele_cnot as u64,
                n_bell_prep: e.ops.bell_prep as u64,
                n_rotate: e.ops.rotate as u64,
                compile_s: 0.0,
                active_volume: e.volume.active,
                bbox_volume: e.volume.bbox,
                eps_total: e.ler.eps_total(),
                p_success: e.ler.p_success(),
                wall_clock_s: e.ler.wall_clock_s,
                t_success_s: e.ler.t_success_s(),
            });
        }
    }
    Ok(rows)
}
