//! FLASQ space-time volume lower bound (Huggins et al. 2025, arXiv:2511.08508,
//! Algorithm 1).
//!
//! Given a logical Clifford+T circuit, this returns the minimal `(L, S, M)` the
//! circuit could reach on `N_tot` tiles under the FLASQ "fluid ancilla" model — a
//! compiler-independent floor against which a compiler's achieved space-time
//! volume is read. The model abstracts routing away (ancilla space/time rearrange
//! freely) while still charging the per-gate spacetime of Cliffords, T gates,
//! and the measurement-depth / reaction-time constraint. It is **not** a
//! compiler.
//!
//! Algorithm 1 is **distance-independent**: it works entirely in logical units
//! and takes `t_react` (logical timesteps) and `v_cult` (blocks per T gate) as
//! direct inputs. Anything that depends on the code distance `d` — converting a
//! wall-clock reaction time to logical steps (`t_react_s / (d * t_cyc_s)`) or
//! pricing a T gate — is the caller's job, computed once and passed in.
//!
//! Units: one *block* = one logical tile held for one logical timestep. Volumes
//! `V`, `S` are in blocks; `N_tot`, `Q` are in tiles; `L` is in logical timesteps;
//! `M` is a magic-state count. 2-qubit-gate path lengths are supplied by a caller
//! `dist(q1, q2)` closure (see [`flasq_estimate`]).

use crate::ir::circuit::Circuit;
use crate::ir::logical::{LogicalOp, LogicalQubit};
use serde::Serialize;

use crate::ler::{measurement_depth_bound, success_from_eps, NoiseParams};

/// Conservative vs optimistic cost-table column (FLASQ Table IV / Appendix A).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Conservative,
    Optimistic,
}

/// FLASQ Algorithm 1 outputs for one `(circuit, arch, mode)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlasqEstimate {
    /// Total logical timesteps: `max(V/A, t_react * D)`.
    pub l: f64,
    /// Total spacetime volume in blocks: `L*Q + V`.
    pub s: f64,
    /// Circuit-aware timesteps: `max(L, merge floor)` — Algorithm 1's `L`
    /// tightened by the circuit's merge-limited dependency floor (see
    /// [`merge_floor`]). Coincides with `l` when the circuit is space- or
    /// reaction-limited rather than dependency-limited.
    pub l_circ: f64,
    /// Circuit-aware spacetime volume: `L_circ*Q + V`.
    pub s_circ: f64,
    /// Magic states consumed (T count).
    pub m: u64,
    /// Sum of per-gate ancilla volume (blocks).
    pub v: f64,
    /// Measurement-depth bound (T-depth for Clifford+T).
    pub d_meas: u32,
    /// Peak algorithmic qubit usage (tiles).
    pub q: u32,
    /// True iff `V/A >= t_react*D` (space-limited rather than reaction-limited).
    pub spacetime_limited: bool,
}

#[derive(Debug, thiserror::Error, Clone, PartialEq)]
pub enum FlasqError {
    #[error("N_tot={0} <= peak qubit usage Q={1}; no fluid ancilla available")]
    NoAncilla(u32, u32),
}

// --------------------------------------------------------------------------- //
// Per-gate volumes (FLASQ Table IV) — only the gates the Clifford+T IR emits   //
// --------------------------------------------------------------------------- //

struct CostCtx {
    mode: Mode,
    /// Full T-gate volume in blocks, supplied by the caller.
    v_cult: f64,
}

fn factor_2q(mode: Mode) -> f64 {
    if mode == Mode::Conservative {
        5.0
    } else {
        2.0
    }
}
fn vol_h(mode: Mode) -> f64 {
    if mode == Mode::Conservative {
        7.0
    } else {
        1.5
    }
}
fn vol_s(mode: Mode) -> f64 {
    if mode == Mode::Conservative {
        5.5
    } else {
        1.5
    }
}
fn vol_t(ctx: &CostCtx) -> f64 {
    ctx.v_cult
}

/// Per-T lattice-surgery volume beyond the reaction wait (FLASQ Table IV):
/// `Vol(T) - Vol(Cultivate) - t_react`.
fn t_surgery(mode: Mode) -> f64 {
    if mode == Mode::Conservative {
        6.0
    } else {
        2.5
    }
}

/// Multiplier on the cultivation volume factor in the per-T volume
/// (FLASQ Table IV).
fn cult_mult(mode: Mode) -> f64 {
    if mode == Mode::Conservative {
        1.5
    } else {
        1.0
    }
}

/// Full per-T volume in blocks at distance `d` (FLASQ Table IV):
/// `t_react + (6.0 | 2.5) + (1.5 | 1.0) * vcult_factor(d)`, with
/// `vcult_factor` from [`NoiseParams::v_cult`]. Under `legacy_cultivation`
/// this collapses to the fixed `v_cult` (the historical whole-T price).
pub fn v_t(noise: &NoiseParams, d: u32, mode: Mode) -> f64 {
    if noise.legacy_cultivation {
        noise.v_cult(d)
    } else {
        noise.t_react_steps(d) + t_surgery(mode) + cult_mult(mode) * noise.v_cult(d)
    }
}

/// Cultivation component of [`v_t`] — the volume [`success_estimate`] peels
/// off `S` for `S_cliff`: only cultivation spacetime escapes the
/// lattice-surgery error charge (its error is end-to-end in `p_mag`); the
/// T merge itself stays error-exposed. Legacy peels the whole fixed `v_cult`.
pub fn v_t_cult(noise: &NoiseParams, d: u32, mode: Mode) -> f64 {
    if noise.legacy_cultivation {
        noise.v_cult(d)
    } else {
        cult_mult(mode) * noise.v_cult(d)
    }
}

fn gate_volume<F: Fn(LogicalQubit, LogicalQubit) -> u32>(
    op: &LogicalOp,
    dist: &F,
    ctx: &CostCtx,
) -> f64 {
    match op {
        // Paulis are tracked in the frame: zero volume (FLASQ zero-cost gates).
        LogicalOp::X { .. } | LogicalOp::Z { .. } => 0.0,
        LogicalOp::H { .. } => vol_h(ctx.mode),
        // S and S-dagger share a volume; T and T-dagger share a volume.
        LogicalOp::S { .. } => vol_s(ctx.mode),
        LogicalOp::T { .. } => vol_t(ctx),
        LogicalOp::Cnot { control, target } => factor_2q(ctx.mode) * dist(*control, *target) as f64,
    }
}

fn gate_t_count(op: &LogicalOp) -> u64 {
    matches!(op, LogicalOp::T { .. }) as u64
}

// --------------------------------------------------------------------------- //
// Placement / path cost                                                       //
// --------------------------------------------------------------------------- //

/// A ready-made `dist` closure for [`flasq_estimate`]: Manhattan distance between
/// two logical qubits laid row-major on a `ceil(sqrt num_qubits)` square grid —
/// the placement-conditional *upper* bound on the bound (sensitivity only). The
/// canonical adjacent-corridor lower bound is just `|_, _| 1`.
pub fn grid_distance(num_qubits: u32) -> impl Fn(LogicalQubit, LogicalQubit) -> u32 + Copy {
    let side = (num_qubits as f64).sqrt().ceil().max(1.0) as u32;
    move |a: LogicalQubit, b: LogicalQubit| {
        let (ar, ac) = (a.0 / side, a.0 % side);
        let (br, bc) = (b.0 / side, b.0 % side);
        ((ar as i64 - br as i64).abs() + (ac as i64 - bc as i64).abs()) as u32
    }
}

/// Peak simultaneous algorithmic-qubit usage. The Clifford+T IR never allocates
/// or deallocates ancilla, so the FLASQ Appendix-B heuristic reduces to the
/// register width. Run [`Circuit::without_dead_qubits`] first so this matches the
/// compiler's dead-qubit elimination.
fn maximum_qubit_usage(circuit: &Circuit) -> u32 {
    circuit.num_qubits()
}

/// Merge-limited schedule floor: the weighted longest path of the circuit DAG
/// under the most optimistic merge-based per-gate latencies — one merge round
/// (one logical timestep) per CNOT / T / S, Paulis and H free (frame- and
/// rotation-tracked). A dependency chain of merges pipelines at one round per
/// gate at best, so no compiler that realizes gates as lattice-surgery merges
/// can schedule below this, however fluid its ancilla.
///
/// Algorithm 1 tracks only volume (`V/A`) and the T-only reaction depth, so on
/// circuits limited by Clifford dependency chains its `L` is unreachable for
/// merge-based realizations; `max(L, merge_floor)` is the circuit-aware bound
/// ([`FlasqEstimate::l_circ`]). It is *not* a floor for teleportation-based
/// realizations: a pre-shared Bell pair consumes a dependent CNOT in reaction
/// time rather than a merge round.
pub fn merge_floor(circuit: &Circuit) -> f64 {
    let weight = |op: &LogicalOp| match op {
        LogicalOp::Cnot { .. } | LogicalOp::T { .. } | LogicalOp::S { .. } => 1.0,
        LogicalOp::H { .. } | LogicalOp::X { .. } | LogicalOp::Z { .. } => 0.0,
    };
    let dag = circuit.to_dag();
    let mut end = vec![0.0f64; dag.len()];
    let mut best = 0.0f64;
    for node in dag.topo() {
        let start = node.preds.iter().map(|&p| end[p]).fold(0.0f64, f64::max);
        end[node.idx] = start + weight(&node.op);
        best = best.max(end[node.idx]);
    }
    best
}

// --------------------------------------------------------------------------- //
// Algorithm 1                                                                 //
// --------------------------------------------------------------------------- //

/// The `(circuit, mode, dist)` half of Algorithm 1 that is **independent of the
/// code distance and the ancilla count** — the Clifford volume `V_cliff`, magic
/// count `M`, measurement depth `D`, and peak qubit usage `Q`. Computing this
/// once (`O(gates)`, incl. the DAG build) lets an `(d, A)` sweep price each point
/// in `O(1)` via [`FlasqInvariants::estimate`] instead of re-summing every gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlasqInvariants {
    /// Per-gate volume with cultivation excluded (T gates contribute 0). The full
    /// Algorithm 1 `V` is `v_cliff + v_cult * M`.
    pub v_cliff: f64,
    /// Magic states consumed (T count) `M`.
    pub m: u64,
    /// Measurement (T-only) depth `D`.
    pub d_meas: u32,
    /// Peak algorithmic-qubit usage `Q`.
    pub q: u32,
    /// Merge-limited dependency floor (see [`merge_floor`]).
    pub l_merge: f64,
    /// Cost-table column `v_cliff` was summed under; fixes the per-T volume
    /// assembly in [`flasq_report_from`].
    pub mode: Mode,
}

/// Compute the distance/ancilla-independent [`FlasqInvariants`] once — this is
/// the `O(gates)` work (gate-volume sum + DAG build). `dist(q1, q2)` charges the
/// Manhattan path length of each 2-qubit gate: `|_, _| 1` for the adjacent
/// lower bound, [`grid_distance`] for the placement-conditional upper bound.
pub fn flasq_invariants(
    circuit: &Circuit,
    mode: Mode,
    dist: impl Fn(LogicalQubit, LogicalQubit) -> u32,
) -> FlasqInvariants {
    // v_cult = 0 → T gates contribute 0, so this is the Clifford-only volume.
    let ctx = CostCtx { mode, v_cult: 0.0 };
    let v_cliff: f64 = circuit
        .ops()
        .iter()
        .map(|op| gate_volume(op, &dist, &ctx))
        .sum();
    let m: u64 = circuit.ops().iter().map(gate_t_count).sum();
    let d_meas = measurement_depth_bound(&circuit.to_dag());
    let q = maximum_qubit_usage(circuit);
    let l_merge = merge_floor(circuit);
    FlasqInvariants {
        v_cliff,
        m,
        d_meas,
        q,
        l_merge,
        mode,
    }
}

impl FlasqInvariants {
    /// Price Algorithm 1's `(L, S)` at `n_tot` tiles — `O(1)`. `t_react` is the
    /// reaction time in logical timesteps and `v_t` the full per-T volume
    /// (both distance-derived by the caller — see [`v_t`] and
    /// [`flasq_report_from`]).
    pub fn estimate(
        &self,
        n_tot: u32,
        t_react: f64,
        v_t: f64,
    ) -> Result<FlasqEstimate, FlasqError> {
        let v = self.v_cliff + v_t * self.m as f64; // full Algorithm 1 V
        if self.q == 0 {
            // Empty (or all-Pauli, qubit-free) circuit: nothing to schedule.
            return Ok(FlasqEstimate {
                l: 0.0,
                s: v,
                l_circ: 0.0,
                s_circ: v,
                m: self.m,
                v,
                d_meas: self.d_meas,
                q: self.q,
                spacetime_limited: true,
            });
        }
        let a = n_tot
            .checked_sub(self.q)
            .filter(|&a| a > 0)
            .ok_or(FlasqError::NoAncilla(n_tot, self.q))?;

        let l_space = v / a as f64;
        // FLASQ reaction-limited time floor: `t_react * D` over the T-only depth.
        let l_react = t_react * self.d_meas as f64;
        let l = l_space.max(l_react);
        let s = l * self.q as f64 + v;
        let l_circ = l.max(self.l_merge);
        Ok(FlasqEstimate {
            l,
            s,
            l_circ,
            s_circ: l_circ * self.q as f64 + v,
            m: self.m,
            v,
            d_meas: self.d_meas,
            q: self.q,
            spacetime_limited: l_space >= l_react,
        })
    }
}

/// Run FLASQ Algorithm 1 for one `(circuit, mode)` and return `(L, S, M, ...)`.
/// Convenience over [`flasq_invariants`] + [`FlasqInvariants::estimate`] for a
/// single `(n_tot, d)`; sweep callers should compute the invariants once and
/// reuse them. `t_react` and `v_t` (full per-T volume) are the
/// distance-derived inputs.
pub fn flasq_estimate(
    circuit: &Circuit,
    n_tot: u32,
    t_react: f64,
    v_t: f64,
    mode: Mode,
    dist: impl Fn(LogicalQubit, LogicalQubit) -> u32,
) -> Result<FlasqEstimate, FlasqError> {
    flasq_invariants(circuit, mode, dist).estimate(n_tot, t_react, v_t)
}

// --------------------------------------------------------------------------- //
// Wall-clock time and success probability (Huggins et al. App. D, Eqs. D6-D9)  //
// --------------------------------------------------------------------------- //

/// Wall-clock time and success probability for one [`FlasqEstimate`] — the
/// quantities in FLASQ Appendix D (Eqs. D6-D9).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SuccessEstimate {
    /// `W = t_cyc * d * L` — wall-clock time for a single execution, seconds (D6).
    pub w_s: f64,
    /// `p_cyc = c_cyc * Lambda^(-(d+1)/2)` — logical error per qubit per cycle.
    pub p_cyc: f64,
    /// `S_cliff = S - v_cult * M` — clifford spacetime charged to lattice surgery.
    pub s_cliff: f64,
    /// `exp(-p_cyc * d * S_cliff)` — lattice-surgery fidelity (first factor, D8).
    pub p_lattice_surgery: f64,
    /// `exp(-p_mag * M)` — cultivation fidelity (second factor, D8).
    pub p_cultivation: f64,
    /// `P_lattice_surgery * P_cultivation` — total per-shot success probability (D8).
    pub p_success: f64,
    /// `W / P_success` — expected time to one successful execution, seconds (D9).
    pub t_success_s: f64,
}

/// Price a FLASQ [`FlasqEstimate`] into wall-clock time and success probability
/// under the physical error model in [`NoiseParams`] (Huggins et al. App. D):
///
/// - `W = t_cyc * d * L`                                       (D6)
/// - `p_cyc = c_cyc * (p_th / p_phys)^(-(d+1)/2)`
/// - `S_cliff = S - v_cult * M`
/// - `P_success = exp(-p_cyc * d * S_cliff - p_mag * M)`       (D8)
/// - `T_success = W / P_success`                               (D9)
///
/// This is the FLASQ-floor counterpart of [`crate::ler::ler_from_exposure`]
/// (the achieved side): both draw their parameters and `p_cyc` from the same
/// [`NoiseParams`], form `W` with [`NoiseParams::wall_clock_s`], and combine the
/// expected-error budget with [`success_from_eps`], so floor and achieved share
/// one D8/D9 convention and cannot drift.
///
/// `v_cult` is the *cultivation component* of the per-T volume `est` was
/// built with (pass [`v_t_cult`] for a [`v_t`]-priced estimate); it peels
/// only cultivation spacetime off `S`, leaving the T lattice-surgery part
/// error-exposed (`p_mag * M` covers cultivation end-to-end). Passing
/// `v_cult = 0.0` charges the full `S`, matching FLASQ's worked table.
pub fn success_estimate(
    est: &FlasqEstimate,
    d: u32,
    v_cult: f64,
    noise: &NoiseParams,
) -> SuccessEstimate {
    let m = est.m as f64;

    let w_s = noise.wall_clock_s(d, est.l);
    let p_cyc = noise.p_cyc(d, 0.0);
    let s_cliff = (est.s - v_cult * m).max(0.0);

    let eps_lattice_surgery = p_cyc * d as f64 * s_cliff;
    let eps_cultivation = if m > 0.0 && !noise.cult_defined(d) {
        f64::INFINITY
    } else {
        noise.p_mag(d) * m
    };
    let (p_success, t_success_s) = success_from_eps(eps_lattice_surgery + eps_cultivation, w_s);

    SuccessEstimate {
        w_s,
        p_cyc,
        s_cliff,
        p_lattice_surgery: (-eps_lattice_surgery).exp(),
        p_cultivation: (-eps_cultivation).exp(),
        p_success,
        t_success_s,
    }
}

/// Every FLASQ entry for one `(circuit, n_tot, d, mode)` under one error model,
/// flat — Algorithm 1's estimate and the D6-D9 pricing merged into a single
/// serde-serializable record (drops straight into a CSV row).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct FlasqReport {
    /// Code distance.
    pub d: u32,
    /// Total tiles (algorithmic + fluid ancilla).
    pub n_tot: u32,
    /// Peak algorithmic-qubit usage `Q`.
    pub q: u32,
    /// Magic states consumed (T count) `M`.
    pub magic_count: u64,
    /// Sum of per-gate ancilla volume `V` (blocks).
    pub v: f64,
    /// Logical timesteps `L = max(V/A, t_react * D)`.
    pub l: f64,
    /// Spacetime volume `S = L*Q + V` (blocks).
    pub s: f64,
    /// Circuit-aware timesteps `max(L, merge floor)` (see [`merge_floor`]).
    pub l_circ: f64,
    /// Circuit-aware spacetime volume `L_circ*Q + V` (blocks).
    pub s_circ: f64,
    /// Expected seconds to one good shot at the circuit-aware floor.
    pub t_success_circ_s: f64,
    /// Clifford spacetime charged to lattice surgery `S_cliff = S - v_cult*M`.
    pub s_cliff: f64,
    /// True iff space-limited rather than reaction-limited.
    pub spacetime_limited: bool,
    /// Logical error per qubit per cycle `p_cyc`.
    pub p_cyc: f64,
    /// Wall-clock seconds per shot `W = t_cyc * d * L` (D6).
    pub wall_clock_s: f64,
    /// Lattice-surgery fidelity `exp(-p_cyc * d * S_cliff)` (D8).
    pub p_lattice_surgery: f64,
    /// Cultivation fidelity `exp(-p_mag * M)` (D8).
    pub p_cultivation: f64,
    /// Per-shot success probability `P_lattice_surgery * P_cultivation` (D8).
    pub p_success: f64,
    /// Expected seconds to one good shot `W / P_success` (D9).
    pub t_success_s: f64,
}

/// Flatten one estimate + its pricing into a [`FlasqReport`] at `(d, n_tot)`.
fn assemble_report(
    d: u32,
    n_tot: u32,
    est: &FlasqEstimate,
    s: &SuccessEstimate,
    t_success_circ_s: f64,
) -> FlasqReport {
    FlasqReport {
        d,
        n_tot,
        q: est.q,
        magic_count: est.m,
        v: est.v,
        l: est.l,
        s: est.s,
        l_circ: est.l_circ,
        s_circ: est.s_circ,
        t_success_circ_s,
        s_cliff: s.s_cliff,
        spacetime_limited: est.spacetime_limited,
        p_cyc: s.p_cyc,
        wall_clock_s: s.w_s,
        p_lattice_surgery: s.p_lattice_surgery,
        p_cultivation: s.p_cultivation,
        p_success: s.p_success,
        t_success_s: s.t_success_s,
    }
}

/// The one-call FLASQ evaluation: given the whole error model in `noise`, price
/// `circuit` on `n_tot` tiles at code distance `d` and return every entry.
///
/// This computes the [`FlasqInvariants`] and then defers to [`flasq_report_from`],
/// which ties `d` to the whole pipeline (derives `t_react`/[`v_t`], so no
/// mismatch is possible). For a sweep over many `(n_tot, d)`, call
/// [`flasq_invariants`] once and [`flasq_report_from`] per point instead — the
/// gate sum + DAG build happen once rather than per point.
pub fn flasq_report(
    circuit: &Circuit,
    n_tot: u32,
    d: u32,
    mode: Mode,
    noise: &NoiseParams,
    dist: impl Fn(LogicalQubit, LogicalQubit) -> u32,
) -> Result<FlasqReport, FlasqError> {
    flasq_report_from(&flasq_invariants(circuit, mode, dist), n_tot, d, noise)
}

/// Price precomputed [`FlasqInvariants`] at `(n_tot, d)` under `noise` — the
/// `O(1)` per-point path. Derives `t_react` and the per-T volume [`v_t`]
/// from `(d, noise, inv.mode)`, runs [`FlasqInvariants::estimate`],
/// translates with [`success_estimate`] (peeling only the cultivation
/// component [`v_t_cult`]), and flattens into a [`FlasqReport`]. Use this in
/// `(d, A)` sweeps.
pub fn flasq_report_from(
    inv: &FlasqInvariants,
    n_tot: u32,
    d: u32,
    noise: &NoiseParams,
) -> Result<FlasqReport, FlasqError> {
    let t_react = noise.t_react_steps(d);
    let est = inv.estimate(n_tot, t_react, v_t(noise, d, inv.mode))?;
    let v_cult = v_t_cult(noise, d, inv.mode);
    let s = success_estimate(&est, d, v_cult, noise);
    // Price the circuit-aware floor with the same D6-D9 pipeline.
    let est_circ = FlasqEstimate {
        l: est.l_circ,
        s: est.s_circ,
        ..est
    };
    let s_circ = success_estimate(&est_circ, d, v_cult, noise);
    Ok(assemble_report(d, n_tot, &est, &s, s_circ.t_success_s))
}

/// The FLASQ floor for one `(circuit, footprint, d, noise)`: Algorithm 1 across
/// both cost-table [`Mode`]s and both placement conventions — the adjacent
/// `|_,_| 1` lower bound and the [`grid_distance`] sqrt-grid upper bound. This is
/// the estimate fan every floor consumer needs; callers map it into their own
/// column layout rather than re-deriving `t_react`/`v_cult` and re-running the
/// four estimates.
#[derive(Debug, Clone)]
pub struct FlasqFloor {
    pub adjacent_cons: Result<FlasqEstimate, FlasqError>,
    pub adjacent_opt: Result<FlasqEstimate, FlasqError>,
    pub grid_cons: Result<FlasqEstimate, FlasqError>,
    pub grid_opt: Result<FlasqEstimate, FlasqError>,
    /// Full per-T volume ([`v_t`]) per cost-table mode.
    pub v_t_cons: f64,
    pub v_t_opt: f64,
}

/// Compute the [`FlasqFloor`] on `circuit` over `footprint_patches` fluid tiles at
/// distance `d`, deriving `t_react` and the per-mode [`v_t`] from `(d, noise)`
/// once. Run [`Circuit::without_dead_qubits`] first (matching the compiler's
/// scoring).
pub fn floor(circuit: &Circuit, footprint_patches: u32, d: u32, noise: &NoiseParams) -> FlasqFloor {
    let t_react = noise.t_react_steps(d);
    let v_t_cons = v_t(noise, d, Mode::Conservative);
    let v_t_opt = v_t(noise, d, Mode::Optimistic);
    let grid = grid_distance(circuit.num_qubits());
    let est = |mode: Mode, v_t: f64, dist: &dyn Fn(LogicalQubit, LogicalQubit) -> u32| {
        flasq_estimate(circuit, footprint_patches, t_react, v_t, mode, dist)
    };
    FlasqFloor {
        adjacent_cons: est(Mode::Conservative, v_t_cons, &|_, _| 1),
        adjacent_opt: est(Mode::Optimistic, v_t_opt, &|_, _| 1),
        grid_cons: est(Mode::Conservative, v_t_cons, &grid),
        grid_opt: est(Mode::Optimistic, v_t_opt, &grid),
        v_t_cons,
        v_t_opt,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-2;

    #[test]
    fn clifford_volumes_match_table() {
        assert_eq!(vol_h(Mode::Conservative), 7.0);
        assert_eq!(vol_h(Mode::Optimistic), 1.5);
        assert_eq!(vol_s(Mode::Conservative), 5.5);
        assert_eq!(vol_s(Mode::Optimistic), 1.5);
        assert_eq!(factor_2q(Mode::Conservative), 5.0);
        assert_eq!(factor_2q(Mode::Optimistic), 2.0);
    }

    #[test]
    fn v_cult_is_user_supplied() {
        let ctx = CostCtx {
            mode: Mode::Conservative,
            v_cult: 9.5,
        };
        assert!((vol_t(&ctx) - 9.5).abs() < 1e-9);
        let ctx_o = CostCtx {
            mode: Mode::Optimistic,
            v_cult: 6.0,
        };
        assert!((vol_t(&ctx_o) - 6.0).abs() < 1e-9);
    }

    #[test]
    fn grid_distance_is_manhattan_on_sqrt_grid() {
        // ceil(sqrt 25)=5: q0 -> (0,0), q19 -> (3,4) -> Manhattan 7.
        let grid = grid_distance(25);
        assert_eq!(grid(LogicalQubit(0), LogicalQubit(19)), 7);
        assert_eq!(grid(LogicalQubit(0), LogicalQubit(0)), 0);
    }

    #[test]
    fn single_t_end_to_end() {
        // Caller prices the T volume outside Algorithm 1.
        let v_cult = 11.185;
        let t_react = 10e-6 / (13.0 * 1e-6);
        let mut c = Circuit::new(1);
        c.push(LogicalOp::t(LogicalQubit(0))).unwrap();
        let est = flasq_estimate(&c, 100, t_react, v_cult, Mode::Conservative, |_, _| 1).unwrap();
        assert_eq!(est.m, 1);
        assert_eq!(est.q, 1);
        assert_eq!(est.d_meas, 1);
        assert!((est.v - 11.185).abs() < EPS);
        assert!((est.l - 0.769).abs() < EPS);
        assert!(!est.spacetime_limited); // reaction-limited
        assert!((est.s - (0.769 + 11.185)).abs() < EPS);
    }

    #[test]
    fn optimistic_never_exceeds_conservative() {
        let mut c = Circuit::new(4);
        for q in 0..3 {
            c.push(LogicalOp::cnot(LogicalQubit(q), LogicalQubit(q + 1)))
                .unwrap();
            c.push(LogicalOp::t(LogicalQubit(q))).unwrap();
            c.push(LogicalOp::h(LogicalQubit(q))).unwrap();
        }
        let cons = flasq_estimate(&c, 64, 0.769, 4.416, Mode::Conservative, |_, _| 1).unwrap();
        let opt = flasq_estimate(&c, 64, 0.769, 4.416, Mode::Optimistic, |_, _| 1).unwrap();
        assert!(opt.s <= cons.s);
        assert!(opt.v <= cons.v);
        // S = L*Q + V identity.
        assert!((cons.s - (cons.l * cons.q as f64 + cons.v)).abs() < 1e-9);
    }

    /// Build a bare estimate carrying only the (L, S, M) the success model reads.
    fn est_lsm(l: f64, s: f64, m: u64) -> FlasqEstimate {
        FlasqEstimate {
            l,
            s,
            l_circ: l,
            s_circ: s,
            m,
            v: 0.0,
            d_meas: 0,
            q: 0,
            spacetime_limited: true,
        }
    }

    #[test]
    fn success_reproduces_flasq_table_10x10() {
        // FLASQ App. D table, "10x10, 4th order" column.
        let ntot = 140.0;
        let lhand = 30_100.0 * 9.0; // nrot * ncycles_per_rot = 270_900
        let m = 30_100 * 19; // nrot * m_avg = 571_900 T gates
        let est = est_lsm(lhand, ntot * lhand, m); // Shand = Ntot * Lhand
        let noise = NoiseParams {
            t_cyc_s: 400e-9,
            p_mag: 2e-7,
            legacy_cultivation: true, // the table's own p_mag, not the data-driven one
            ..NoiseParams::default()  // p_phys 1e-3, p_th 1e-2, c_cyc 0.03
        };
        let r = success_estimate(&est, 14, 3.0, &noise);
        assert!((r.p_cyc - 9.487e-10).abs() < 1e-12, "p_cyc={}", r.p_cyc);
        assert!((r.w_s - 1.517).abs() < EPS, "W={}", r.w_s); // table 1.52 s
        assert!(
            (r.p_cultivation - 0.8919).abs() < 1e-3,
            "P_cult={}",
            r.p_cultivation
        );
        // S_cliff (Eq. D8) gives P_ls ~ 0.618 vs the table's full-S 0.6038.
        assert!(
            (r.p_lattice_surgery - 0.6183).abs() < 2e-3,
            "P_ls={}",
            r.p_lattice_surgery
        );
        assert!(
            (r.t_success_s - 2.751).abs() < 1e-2,
            "T_success={}",
            r.t_success_s
        );
    }

    #[test]
    fn success_table_full_s_matches_when_vcult_zero() {
        // With v_cult = 0 (S_cliff == S) the lattice-surgery factor matches the
        // FLASQ table's full-Shand convention: P_lattice_surgery = 0.6038.
        let est = est_lsm(270_900.0, 140.0 * 270_900.0, 30_100 * 19);
        let noise = NoiseParams {
            t_cyc_s: 400e-9,
            p_mag: 2e-7,
            legacy_cultivation: true,
            ..NoiseParams::default()
        };
        let r = success_estimate(&est, 14, 0.0, &noise);
        assert!(
            (r.p_lattice_surgery - 0.6038).abs() < 2e-3,
            "P_ls={}",
            r.p_lattice_surgery
        );
    }

    #[test]
    fn success_reproduces_flasq_table_11x11() {
        // FLASQ App. D table, "11x11, 2nd order" column.
        let ntot = 160.0;
        let lhand = 7_381.0 * 10.0; // 73_810
        let m = 7_381 * 17; // 125_477 T gates
        let est = est_lsm(lhand, ntot * lhand, m);
        let noise = NoiseParams {
            t_cyc_s: 1e-6,
            p_mag: 3e-7,
            legacy_cultivation: true,
            ..NoiseParams::default() // p_phys 1e-3, p_th 1e-2, c_cyc 0.03
        };
        let r = success_estimate(&est, 13, 3.0, &noise);
        assert!((r.p_cyc - 3e-9).abs() < 1e-11, "p_cyc={}", r.p_cyc);
        assert!((r.w_s - 0.9595).abs() < EPS, "W={}", r.w_s); // table 0.96 s
        assert!(
            (r.p_cultivation - 0.9630).abs() < 1e-3,
            "P_cult={}",
            r.p_cultivation
        );
        assert!(
            (r.p_lattice_surgery - 0.6403).abs() < 2e-3,
            "P_ls={}",
            r.p_lattice_surgery
        );
    }

    #[test]
    fn merge_floor_counts_dependency_chains() {
        // Three CNOTs chained on shared qubits: one merge round each.
        let mut c = Circuit::new(4);
        for q in 0..3 {
            c.push(LogicalOp::cnot(LogicalQubit(q), LogicalQubit(q + 1)))
                .unwrap();
        }
        assert_eq!(merge_floor(&c), 3.0);
        // Free Cliffords do not lengthen the chain.
        c.push(LogicalOp::h(LogicalQubit(3))).unwrap();
        assert_eq!(merge_floor(&c), 3.0);
    }

    #[test]
    fn l_circ_tightens_dependency_limited_circuits() {
        // A long CNOT chain on 2 qubits: tiny V, zero T-depth — Algorithm 1's L
        // is far below the merge floor, so the circuit-aware L takes over and
        // S grows accordingly.
        let mut c = Circuit::new(2);
        for _ in 0..10 {
            c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
                .unwrap();
        }
        let est = flasq_estimate(&c, 32, 0.769, 4.416, Mode::Optimistic, |_, _| 1).unwrap();
        assert!(est.l < 10.0);
        assert_eq!(est.l_circ, 10.0);
        assert!((est.s_circ - (est.l_circ * est.q as f64 + est.v)).abs() < 1e-9);
        // A reaction-limited T chain leaves the FLASQ L in charge when it
        // already exceeds the merge floor.
        let mut t_chain = Circuit::new(1);
        for _ in 0..5 {
            t_chain.push(LogicalOp::t(LogicalQubit(0))).unwrap();
        }
        let est = flasq_estimate(&t_chain, 32, 2.0, 4.416, Mode::Optimistic, |_, _| 1).unwrap();
        assert_eq!(est.l, 10.0); // t_react * D = 2.0 * 5
        assert_eq!(est.l_circ, est.l);
    }

    #[test]
    fn no_ancilla_errors() {
        let mut c = Circuit::new(4);
        c.push(LogicalOp::t(LogicalQubit(0))).unwrap();
        // n_tot == Q, so no fluid ancilla.
        assert!(matches!(
            flasq_estimate(&c, 4, 0.769, 4.416, Mode::Conservative, |_, _| 1),
            Err(FlasqError::NoAncilla(4, 4))
        ));
    }

    #[test]
    fn report_matches_manual_composition() {
        // flasq_report must derive t_react/v_t from (d, noise, mode) and peel
        // the SAME cultivation component — identical to composing by hand.
        let mut c = Circuit::new(3);
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
            .unwrap();
        c.push(LogicalOp::t(LogicalQubit(1))).unwrap();
        c.push(LogicalOp::h(LogicalQubit(2))).unwrap();
        let noise = NoiseParams::default();
        let d = 7;

        let r = flasq_report(&c, 32, d, Mode::Optimistic, &noise, |_, _| 1).unwrap();

        let t_react = noise.t_react_steps(d);
        let vt = v_t(&noise, d, Mode::Optimistic);
        let est = flasq_estimate(&c, 32, t_react, vt, Mode::Optimistic, |_, _| 1).unwrap();
        let succ = success_estimate(&est, d, v_t_cult(&noise, d, Mode::Optimistic), &noise);
        assert_eq!(r.s, est.s);
        assert_eq!(r.l, est.l);
        assert_eq!(r.magic_count, est.m);
        assert_eq!(r.s_cliff, succ.s_cliff);
        assert_eq!(r.p_success, succ.p_success);
        assert_eq!(r.t_success_s, succ.t_success_s);
        assert_eq!(r.wall_clock_s, succ.w_s);
    }

    #[test]
    fn legacy_report_reproduces_fixed_v_cult_pricing() {
        // legacy_cultivation collapses v_t and the S_cliff peel to the fixed
        // 2.0 blocks per T — the pre-table pricing, bit-for-bit.
        let mut c = Circuit::new(2);
        c.push(LogicalOp::t(LogicalQubit(0))).unwrap();
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
            .unwrap();
        let noise = NoiseParams {
            legacy_cultivation: true,
            ..NoiseParams::default()
        };
        let d = 9;
        for mode in [Mode::Conservative, Mode::Optimistic] {
            assert_eq!(v_t(&noise, d, mode), 2.0);
            assert_eq!(v_t_cult(&noise, d, mode), 2.0);
            let r = flasq_report(&c, 16, d, mode, &noise, |_, _| 1).unwrap();
            let t_react = noise.t_react_steps(d);
            let est = flasq_estimate(&c, 16, t_react, 2.0, mode, |_, _| 1).unwrap();
            assert_eq!(r.s, est.s);
            assert_eq!(r.s_cliff, (est.s - 2.0 * est.m as f64).max(0.0));
            let succ = success_estimate(&est, d, 2.0, &noise);
            assert_eq!(r.p_success, succ.p_success);
        }
    }

    /// Golden alignment against the FLASQ reference implementation
    /// (Qualtran PR #1842). Reference values from `apply_flasq_cost_model`
    /// with counts {t: 3, hadamard: 2, s_gate: 1, cnot: 2}, span
    /// {connect: 2, compute: 2} (two adjacent CNOTs), measurement depth 2,
    /// 32 total tiles, Q = 3, d = 13, t_react = 10/13 timesteps, and
    /// V_CULT_FACTOR = 15310.038084769269 / (2*14^2*13) — the cultivation row
    /// selected at p_phys = 1e-3, p_cult <= 1e-6 (this repo's table).
    #[test]
    fn golden_matches_flasq_reference_bound_assembly() {
        let rel = |a: f64, b: f64| (a - b).abs() / b.abs();
        let noise = NoiseParams::default();
        let d = 13;

        // t q0; t q1; t q0 (T-depth 2); h q0; h q1; s q2; cnot 0-1; cnot 1-2.
        let mut c = Circuit::new(3);
        c.push(LogicalOp::t(LogicalQubit(0))).unwrap();
        c.push(LogicalOp::t(LogicalQubit(1))).unwrap();
        c.push(LogicalOp::t(LogicalQubit(0))).unwrap();
        c.push(LogicalOp::h(LogicalQubit(0))).unwrap();
        c.push(LogicalOp::h(LogicalQubit(1))).unwrap();
        c.push(LogicalOp::s(LogicalQubit(2))).unwrap();
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
            .unwrap();
        c.push(LogicalOp::cnot(LogicalQubit(1), LogicalQubit(2)))
            .unwrap();

        // (v_t, v_t_cult, V, L, S, S_cliff) printed by the reference.
        let golden = [
            (
                Mode::Conservative,
                11.275717646615758,
                4.506486877384988,
                63.327152939847274,
                2.183694928960251,
                69.87823772672803,
                56.358777094573064,
            ),
            (
                Mode::Optimistic,
                6.273555354154095,
                3.0043245849233258,
                27.320666062462287,
                1.53846153846154,
                31.936050677846907,
                22.92307692307693,
            ),
        ];
        for (mode, g_vt, g_vtc, g_v, g_l, g_s, g_s_cliff) in golden {
            assert!(rel(v_t(&noise, d, mode), g_vt) < 1e-6, "{mode:?} v_t");
            assert!(
                rel(v_t_cult(&noise, d, mode), g_vtc) < 1e-6,
                "{mode:?} v_t_cult"
            );
            let r = flasq_report(&c, 32, d, mode, &noise, |_, _| 1).unwrap();
            assert_eq!(r.magic_count, 3);
            assert!(rel(r.v, g_v) < 1e-6, "{mode:?} V: {} vs {g_v}", r.v);
            assert!(rel(r.l, g_l) < 1e-6, "{mode:?} L: {} vs {g_l}", r.l);
            assert!(rel(r.s, g_s) < 1e-6, "{mode:?} S: {} vs {g_s}", r.s);
            assert!(
                rel(r.s_cliff, g_s_cliff) < 1e-6,
                "{mode:?} S_cliff: {} vs {g_s_cliff}",
                r.s_cliff
            );
        }
    }
}
