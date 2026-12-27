//! The scheduler: which ready gates the standing configuration serves now.
//!
//! Pure — it reads the [`Machine`] and mutates nothing. [`schedule`] returns
//! each served gate already rendered to physical ops; the compile loop records
//! them and advances the frontier. When it returns empty, nothing routes and the
//! caller hands the frontier to the [reconfigurer](crate::compile::reconfigurer).

use std::collections::BTreeSet;

use rustc_hash::FxHashSet;

use crate::compile::frontier::Frontier;
use crate::compile::geometry::{Cell, Slot};
use crate::compile::machine::Machine;
use crate::ir::dag::Operation;
use crate::ir::logical::LogicalOp;
use crate::ir::physical::{PhysicalOp, PhysicalQubit};

/// How many cultivation sites the ancilla search collects before scoring them
/// by earliest-ready start time.
const ANCILLA_CANDIDATES: usize = 8;

/// A served gate: its DAG node, and the physical ops realizing it.
pub struct Served {
    pub node: usize,
    pub ops: Vec<PhysicalOp>,
}

/// Gates proven unroutable at a geometry epoch. A gate that failed with no
/// cells reserved cannot route while the geometry stands — reservations only
/// shrink the free space — so it is skipped without re-searching until the
/// epoch moves.
#[derive(Default)]
pub struct FailMemo {
    epoch: u64,
    failed: FxHashSet<usize>,
}

pub fn schedule(machine: &Machine, frontier: &Frontier, memo: &mut FailMemo) -> Vec<Served> {
    if memo.epoch != machine.geometry_epoch() {
        memo.epoch = machine.geometry_epoch();
        memo.failed.clear();
    }
    let mut reserved: FxHashSet<Cell> = FxHashSet::default();
    let mut served = Vec::new();
    // Attempt the most critical gates first, so a long-corridor gate low on the
    // critical path can't reserve cells a critical gate needs this tick.
    for node in frontier.by_criticality() {
        if memo.failed.contains(&node) {
            continue;
        }
        if let Some((ops, used)) = route(machine, frontier.op(node), &reserved) {
            reserved.extend(used);
            served.push(Served { node, ops });
        } else if reserved.is_empty() {
            memo.failed.insert(node);
        }
    }
    served
}

/// Route one gate under the current config, rendered to ops. Returns the ops
/// and the cells they occupy (to reserve), or `None` if it can't route now.
fn route(
    machine: &Machine,
    op: LogicalOp,
    reserved: &FxHashSet<Cell>,
) -> Option<(Vec<PhysicalOp>, Vec<Cell>)> {
    let grid = machine.grid();
    match op {
        LogicalOp::Cnot { control, target } => {
            let (a, b) = (grid.slot_of(control), grid.slot_of(target));
            // Two realizations compete on ASAP completion time. Teleportation
            // finishes in one round but needs its Bell prep hidden on cells
            // that were idle beforehand; the corridor needs no prep but holds
            // everything for two rounds. Freshly reshaped or contended cells
            // make the prep visible, and then the corridor wins.
            // RUSHHOUR_NO_TELEPORT removes the teleported realization from the
            // competition -- the ablation switch that measures what it buys.
            static NO_TELEPORT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let off = *NO_TELEPORT.get_or_init(|| std::env::var("RUSHHOUR_NO_TELEPORT").is_ok());
            let tele = if off {
                None
            } else {
                tele_cnot(machine, a, b, reserved)
            };
            let corridor = corridor_cnot(machine, a, b, reserved);
            match (tele, corridor) {
                (Some((t_done, t_serve)), Some((c_done, c_serve))) => {
                    Some(if t_done < c_done { t_serve } else { c_serve })
                }
                (Some((_, t_serve)), None) => Some(t_serve),
                (None, Some((_, c_serve))) => Some(c_serve),
                (None, None) => None,
            }
        }
        LogicalOp::T { qubit, adjoint } => {
            magic(machine, grid.slot_of(qubit), reserved, Magic::T { adjoint })
        }
        LogicalOp::S { qubit, adjoint } => {
            magic(machine, grid.slot_of(qubit), reserved, Magic::S { adjoint })
        }
        LogicalOp::H { qubit } => Some((
            vec![PhysicalOp::H {
                patch: machine.patch(grid.cell_of(grid.slot_of(qubit))),
            }],
            Vec::new(),
        )),
        LogicalOp::X { qubit } => Some((
            vec![PhysicalOp::X {
                patch: machine.patch(grid.cell_of(grid.slot_of(qubit))),
            }],
            Vec::new(),
        )),
        LogicalOp::Z { qubit } => Some((
            vec![PhysicalOp::Z {
                patch: machine.patch(grid.cell_of(grid.slot_of(qubit))),
            }],
            Vec::new(),
        )),
    }
}

/// How many teleported-CNOT routes to score by earliest start time.
const TELE_CANDIDATES: usize = 8;

/// A rendered CNOT realization: the ops and cells (as [`route`] returns them)
/// plus its ASAP completion time, for the tele-vs-corridor comparison.
type Realized = (f64, (Vec<PhysicalOp>, Vec<Cell>));

/// Serve a CNOT by teleportation: split a Bell pair whose halves are born
/// directly on the operands' boundary entries — the prep strip runs anywhere
/// through free space and is held for one round; the consuming double-merge
/// then touches only the operands and the halves. The prep depends only on
/// the strip's cells, so the ASAP clock pulls it earlier whenever they were
/// idle; a dependent CNOT chain advances one round per gate. Scoring the
/// candidates by earliest merge start makes the picker alternate sites on its
/// own. `None` when the free space offers no parity-consistent strip.
fn tele_cnot(machine: &Machine, a: Slot, b: Slot, reserved: &FxHashSet<Cell>) -> Option<Realized> {
    let grid = machine.grid();
    let candidates = grid.tele_candidates(a, b, reserved, TELE_CANDIDATES);
    let (ca, cb) = (grid.cell_of(a), grid.cell_of(b));
    let (control, target) = (machine.patch(ca), machine.patch(cb));
    let operand_free = machine.free_time(control).max(machine.free_time(target));

    let mut chosen: Option<&crate::compile::grid::TeleRoute> = None;
    let mut best = f64::INFINITY;
    for cand in &candidates {
        let strip_free = cand
            .prep_path
            .iter()
            .chain([&cand.ctrl_half, &cand.tgt_half])
            .map(|&c| machine.free_time(machine.patch(c)))
            .fold(0.0f64, f64::max);
        let chain_free = cand
            .ctrl_chain
            .iter()
            .chain(&cand.tgt_chain)
            .map(|&c| machine.free_time(machine.patch(c)))
            .fold(0.0f64, f64::max);
        let prep_end = strip_free + 1.0;
        let start = prep_end.max(operand_free).max(chain_free);
        if start < best {
            best = start;
            chosen = Some(cand);
        }
    }
    let route = chosen?;
    let path_of = |chain: &[Cell], half: Cell| -> BTreeSet<PhysicalQubit> {
        chain
            .iter()
            .filter(|&&c| c != half)
            .map(|&c| machine.patch(c))
            .collect()
    };
    let prep = PhysicalOp::BellPrep {
        a: machine.patch(route.ctrl_half),
        b: machine.patch(route.tgt_half),
        path: route.prep_path.iter().map(|&c| machine.patch(c)).collect(),
        rot_a: route.rot_ctrl,
        rot_b: route.rot_tgt,
        kind: route.kind,
    };
    let merge = PhysicalOp::TeleCnot {
        control,
        ctrl_half: machine.patch(route.ctrl_half),
        tgt_half: machine.patch(route.tgt_half),
        target,
        ctrl_path: path_of(&route.ctrl_chain, route.ctrl_half),
        tgt_path: path_of(&route.tgt_chain, route.tgt_half),
    };
    let done = best + merge.duration_with(machine.cult_rounds());
    let mut used = route.prep_path.clone();
    used.extend(route.ctrl_chain.iter().copied());
    used.extend(route.tgt_chain.iter().copied());
    Some((done, (vec![prep, merge], used)))
}

/// Serve a CNOT through a merge corridor (two rounds holding the corridor and
/// both operands). `None` when no free path reaches both boundaries.
fn corridor_cnot(
    machine: &Machine,
    a: Slot,
    b: Slot,
    reserved: &FxHashSet<Cell>,
) -> Option<Realized> {
    let grid = machine.grid();
    let corridor = grid.route_merge(a, b, reserved)?;
    let (ca, cb) = (grid.cell_of(a), grid.cell_of(b));
    let path: BTreeSet<PhysicalQubit> = corridor
        .path
        .iter()
        .filter(|&&c| c != ca && c != cb)
        .map(|&c| machine.patch(c))
        .collect();
    let op = PhysicalOp::Cnot {
        control: machine.patch(ca),
        target: machine.patch(cb),
        path,
    };
    let start = op
        .operands()
        .iter()
        .map(|&p| machine.free_time(p))
        .fold(0.0f64, f64::max);
    let done = start + op.duration_with(machine.cult_rounds());
    Some((done, (vec![op], corridor.path)))
}

/// Cultivate a magic / |Y⟩ ancilla by the target's Z-boundary and merge it in.
fn magic(
    machine: &Machine,
    slot: Slot,
    reserved: &FxHashSet<Cell>,
    kind: Magic,
) -> Option<(Vec<PhysicalOp>, Vec<Cell>)> {
    let grid = machine.grid();
    let candidates = grid.ancilla_candidates(slot, reserved, ANCILLA_CANDIDATES);
    let target_cell = grid.cell_of(slot);
    let target_patch = machine.patch(target_cell);
    // No reachable cultivation site — the boundary needs a reshape.
    let (cell, chain) = pick_ancilla(
        target_patch,
        candidates,
        machine,
        kind.prep(machine.cult_rounds()),
    )?;
    let ancilla_patch = machine.patch(cell);
    let path: BTreeSet<PhysicalQubit> = chain
        .iter()
        .filter(|&&c| c != target_cell && c != cell)
        .map(|&c| machine.patch(c))
        .collect();
    let mut used = chain;
    used.push(cell);
    let ops = match kind {
        Magic::T { adjoint } => vec![
            PhysicalOp::CultivateMagic {
                patch: ancilla_patch,
            },
            PhysicalOp::T {
                target: target_patch,
                magic: ancilla_patch,
                path,
                adjoint,
            },
            // Conditional Clifford correction, reserved worst-case. Touches only
            // the magic patch, so it frees the patch without extending the data
            // qubit's critical path.
            PhysicalOp::MeasureY {
                patch: ancilla_patch,
            },
        ],
        Magic::S { adjoint } => vec![
            PhysicalOp::PrepareY {
                patch: ancilla_patch,
            },
            PhysicalOp::S {
                target: target_patch,
                y_patch: ancilla_patch,
                path,
                adjoint,
            },
        ],
    };
    Some((ops, used))
}

/// Pick the candidate whose cultivation finishes earliest — so consecutive T/S
/// on a target pipeline instead of serializing. Reads each candidate's
/// `free_time` off the machine clock. `None` if there are no candidates.
fn pick_ancilla(
    target_patch: PhysicalQubit,
    candidates: Vec<(Cell, Vec<Cell>)>,
    machine: &Machine,
    prep: f64,
) -> Option<(Cell, Vec<Cell>)> {
    let target_free = machine.free_time(target_patch);
    let mut chosen = None;
    let mut best = f64::INFINITY;
    for (cell, chain) in candidates {
        let prep_ready = machine.free_time(machine.patch(cell)) + prep;
        let chain_ready = chain
            .iter()
            .map(|c| machine.free_time(machine.patch(*c)))
            .fold(0.0f64, f64::max);
        let start = prep_ready.max(target_free).max(chain_ready);
        if start < best {
            chosen = Some((cell, chain));
            best = start;
        }
    }
    chosen
}

/// A magic-consuming gate and its adjoint sign.
#[derive(Clone, Copy)]
enum Magic {
    T { adjoint: bool },
    S { adjoint: bool },
}

impl Magic {
    /// The preparation latency the ASAP scheduler charges before the ancilla is
    /// ready: the duration of the cultivation/|Y⟩ op this gate will emit, at
    /// the machine's cultivation occupancy. Read off that op so the prediction
    /// can never drift from the duration the machine clock will charge.
    fn prep(self, cult_rounds: f64) -> f64 {
        let probe = PhysicalQubit::new(0, 0);
        match self {
            Magic::T { .. } => {
                PhysicalOp::CultivateMagic { patch: probe }.duration_with(cult_rounds)
            }
            Magic::S { .. } => PhysicalOp::PrepareY { patch: probe }.duration_with(cult_rounds),
        }
    }
}
