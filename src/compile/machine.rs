//! The compiler's single live state.
//!
//! A [`Machine`] owns the slide configuration (where every qubit sits, the
//! corridor, the rotations), the ASAP timing clock, and the program being
//! built. It is the one source of truth the planners read and the only thing
//! the compile loop mutates — there is no second model of the lattice to drift
//! against. Physical validity of the finished program is established afterwards
//! by replaying it through a [`LatticeState`](crate::ir::state::LatticeState):
//! the driver's final self-check, and the independent certify oracle.

use crate::compile::geometry::{Cell, Slot};
use crate::compile::grid::SlideGrid;
use crate::ir::clock::Clock;
use crate::ir::logical::{LogicalOp, LogicalQubit};
use crate::ir::physical::{PhysicalOp, PhysicalQubit, Rotation};

/// The slide configuration, the ASAP clock, and the emitted program — the whole
/// mutable state of a compilation, behind one owner.
pub struct Machine {
    grid: SlideGrid,
    clock: Clock,
    ops: Vec<PhysicalOp>,
    /// Bumped whenever routability can change — a binding, an H flipping a
    /// rotation, or a reshape. The scheduler's failure memo keys on it: while
    /// the epoch stands, a gate that failed to route with no reservations
    /// cannot start routing (reservations only shrink the free space).
    geometry_epoch: u64,
}

impl Machine {
    /// A machine over an empty `data_n × data_m` slide grid in the all-NW
    /// configuration, with an empty program and a zeroed clock scheduling
    /// `CultivateMagic` at `cult_rounds` logical timesteps
    /// ([`crate::ler::NoiseParams::cult_occupancy_rounds`] for the target
    /// distance's occupancy class).
    pub fn new(data_n: u32, data_m: u32, cult_rounds: f64) -> Self {
        Self {
            grid: SlideGrid::new_nw(data_n, data_m),
            clock: Clock::with_cult_rounds(cult_rounds),
            ops: Vec::new(),
            geometry_epoch: 0,
        }
    }

    // ----------------------------- reads -----------------------------
    // The planners build on these; none of them mutate.

    /// The slide configuration: positions, corridor, rotations, and bindings.
    pub fn grid(&self) -> &SlideGrid {
        &self.grid
    }

    /// Monotone counter of geometry changes (bindings, rotation flips,
    /// reshapes) — the validity horizon of routability conclusions.
    pub fn geometry_epoch(&self) -> u64 {
        self.geometry_epoch
    }

    /// ASAP free time of a patch (0.0 if it has never been touched).
    pub fn free_time(&self, patch: PhysicalQubit) -> f64 {
        self.clock.free_time(patch)
    }

    /// The cultivation occupancy this machine's clock schedules with. The
    /// scheduler's readiness predictions must use the same value so they
    /// cannot drift from the recorded schedule.
    pub fn cult_rounds(&self) -> f64 {
        self.clock.cult_rounds()
    }

    /// Flip a geometry cell into its physical patch under the grid's frame.
    pub fn patch(&self, cell: Cell) -> PhysicalQubit {
        self.grid.frame().patch(cell)
    }

    /// ASAP makespan of the program so far.
    pub fn timespan(&self) -> f64 {
        self.clock.timespan()
    }

    /// The program built so far.
    pub fn ops(&self) -> &[PhysicalOp] {
        &self.ops
    }

    // ----------------------------- mutations -----------------------------
    // Only the compile loop calls these.

    /// Bind `qubit` to `slot` and allocate its patch.
    pub fn alloc(&mut self, qubit: LogicalQubit, slot: Slot) {
        self.grid.bind(qubit, slot);
        self.geometry_epoch += 1;
        let patch = self.patch(self.grid.cell_of(slot));
        self.record(PhysicalOp::Alloc {
            qubit,
            patch,
            rotation: Rotation::Xz,
        });
    }

    /// Serve one gate: record the ops realizing it and apply its effect on the
    /// configuration. The only such effect is an H exchanging a qubit's X and Z
    /// boundaries; recording and the rotation flip happen together so the
    /// program and the grid never disagree about a served gate.
    pub fn serve(&mut self, ops: Vec<PhysicalOp>, gate: LogicalOp) {
        for op in ops {
            self.record(op);
        }
        if let LogicalOp::H { qubit } = gate {
            let slot = self.grid.slot_of(qubit);
            self.grid.flip_rotation(slot);
            self.geometry_epoch += 1;
        }
    }

    /// Commit a reshape: record the moves that realize it, then adopt the new
    /// configuration. The moves and the new grid come from the same solve, so
    /// the program and the live state advance together.
    pub fn commit_reshape(&mut self, grid: SlideGrid, moves: Vec<PhysicalOp>) {
        for op in moves {
            self.record(op);
        }
        self.grid = grid;
        self.geometry_epoch += 1;
    }

    /// Consume the machine, yielding the program.
    pub fn into_ops(self) -> Vec<PhysicalOp> {
        self.ops
    }

    // ----------------------------- internals -----------------------------

    /// ASAP-schedule `op` against the clock, then append it.
    fn record(&mut self, op: PhysicalOp) {
        self.clock.tick(&op);
        self.ops.push(op);
    }
}
