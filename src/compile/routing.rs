//! Routing / lowering pass: serve a *placed* circuit gate by gate, reshaping when
//! stuck, and emit the physical-op program.
//!
//! The last of four passes. By the time it runs, the architecture, layout, and
//! placement passes have chosen the data region and bound every qubit to a slot (a
//! [`Placed`]). This pass neither sizes the grid nor places qubits — it only
//! decides, each tick, whether to route ready gates or reshape the standing
//! configuration, and lowers the result to physical ops. [`GreedyRouter`] owns the
//! loop and is the sole mutator; the per-tick policy ([`Strategy`]) is a pure input.

use crate::compile::compiler::StrategyKind;
use crate::compile::driver::{reject_self_loops, validate_program};
use crate::compile::error::CompileError;
use crate::compile::frontier::Frontier;
use crate::compile::machine::Machine;
use crate::compile::placement::Placed;
use crate::compile::reconfigurer::{reconfigure, Reshape};
use crate::compile::schedule::{schedule, FailMemo, Served};
use crate::ir::circuit::Circuit;
use crate::ir::physical::PhysicalOp;

/// Serve a *placed* circuit and lower it to a physical-op program. New routers are
/// new types; the [factory](StrategyKind::build) is the only place that knows the
/// catalog.
pub trait RoutingPass {
    fn route(&self, circuit: &Circuit, placed: &Placed) -> Result<Vec<PhysicalOp>, CompileError>;
}

impl StrategyKind {
    /// Construct the routing pass this selector names, at the legacy
    /// cultivation occupancy of 2.0 rounds.
    pub fn build(self) -> Box<dyn RoutingPass> {
        self.build_with(2.0)
    }

    /// Construct the routing pass this selector names, scheduling
    /// `CultivateMagic` at `cult_rounds` logical timesteps (see
    /// [`crate::compile::compiler::CompilePlan::cult_rounds`]).
    pub fn build_with(self, cult_rounds: f64) -> Box<dyn RoutingPass> {
        match self {
            StrategyKind::Greedy => Box::new(GreedyRouter::new(GreedyStrategy, cult_rounds)),
            StrategyKind::OneGatePerTick => {
                Box::new(GreedyRouter::new(OneGatePerTick, cult_rounds))
            }
        }
    }
}

/// One tick's decision: serve a batch of ready gates, reshape the layout to
/// unstick a stalled frontier, or stop because the frontier is exhausted.
pub enum Step {
    Serve(Vec<Served>),
    // Boxed: a `Reshape` carries a whole `SlideGrid`, dwarfing the other
    // variants. One `Step` is built and consumed per tick, so the indirection
    // costs nothing.
    Reshape(Box<Reshape>),
    Done,
}

/// A per-tick policy. Reads the machine and frontier, decides the next [`Step`];
/// it mutates nothing — the loop applies the result. A strategy returns
/// [`Step::Done`] exactly when the frontier is exhausted.
pub trait Strategy {
    fn step(
        &self,
        machine: &Machine,
        frontier: &Frontier,
        memo: &mut FailMemo,
    ) -> Result<Step, CompileError>;
}

/// Reshape to serve the stalled frontier, or fail if no configuration does. The
/// `NoConfiguration` dimensions come off the grid, which holds the data region.
fn reshape_step(machine: &Machine, frontier: &Frontier) -> Result<Step, CompileError> {
    // RUSHHOUR_STATIC freezes the initial free-space configuration: a stalled
    // frontier fails instead of reshaping. This is the ablation switch that
    // measures what reconfiguration itself buys -- with it set, the compiler,
    // ISA, layouts, and realizations are unchanged, but any operating point
    // that needs a reshape becomes uncompilable.
    if std::env::var("RUSHHOUR_STATIC").is_ok() {
        return Err(CompileError::NoConfiguration {
            n: machine.grid().n(),
            m: machine.grid().m(),
        });
    }
    match reconfigure(machine, frontier)? {
        Some(reshape) => Ok(Step::Reshape(Box::new(reshape))),
        None => Err(CompileError::NoConfiguration {
            n: machine.grid().n(),
            m: machine.grid().m(),
        }),
    }
}

/// Serve every ready gate the standing configuration routes this tick; reshape
/// only when none route.
pub struct GreedyStrategy;

impl Strategy for GreedyStrategy {
    fn step(
        &self,
        machine: &Machine,
        frontier: &Frontier,
        memo: &mut FailMemo,
    ) -> Result<Step, CompileError> {
        if frontier.done() {
            return Ok(Step::Done);
        }
        let served = schedule(machine, frontier, memo);
        if served.is_empty() {
            reshape_step(machine, frontier)
        } else {
            Ok(Step::Serve(served))
        }
    }
}

/// Serve at most one ready gate per tick; reshape only when none route. Routes
/// strictly less in parallel than [`GreedyStrategy`], exercising the other
/// control path through the loop.
pub struct OneGatePerTick;

impl Strategy for OneGatePerTick {
    fn step(
        &self,
        machine: &Machine,
        frontier: &Frontier,
        memo: &mut FailMemo,
    ) -> Result<Step, CompileError> {
        if frontier.done() {
            return Ok(Step::Done);
        }
        let mut served = schedule(machine, frontier, memo);
        if served.is_empty() {
            reshape_step(machine, frontier)
        } else {
            served.truncate(1);
            Ok(Step::Serve(served))
        }
    }
}

/// The router: route a placed circuit under a per-tick `strategy`. Holds no
/// spatial state — the [`Placed`] it routes already fixes the data region and
/// every qubit's slot.
pub struct GreedyRouter<S: Strategy> {
    strategy: S,
    /// Logical timesteps a `CultivateMagic` op holds its patch in the ASAP
    /// schedule; the [`Machine`]'s clock is constructed with it (see
    /// [`crate::ir::physical::PhysicalOp::duration_with`]).
    cult_rounds: f64,
}

impl<S: Strategy> GreedyRouter<S> {
    pub fn new(strategy: S, cult_rounds: f64) -> Self {
        Self {
            strategy,
            cult_rounds,
        }
    }
}

impl<S: Strategy> RoutingPass for GreedyRouter<S> {
    /// Route the already-placed circuit. Binds each qubit to its slot, then serves
    /// the circuit gate by gate; this loop is the sole mutator and the only place
    /// ops are emitted. The finished program is translation-validated before it is
    /// handed back.
    fn route(&self, circuit: &Circuit, placed: &Placed) -> Result<Vec<PhysicalOp>, CompileError> {
        reject_self_loops(circuit)?;
        let mut machine = Machine::new(placed.data_n, placed.data_m, self.cult_rounds);

        // Bind each qubit and allocate its patch in placement order; the alloc
        // order is what fixes the emitted `Alloc` sequence. Slots no qubit binds
        // stay phantom — they slide along in the bookkeeping but carry no patch.
        for &(qubit, slot) in &placed.qubits {
            machine.alloc(qubit, slot);
        }

        let dag = circuit.to_dag();
        let mut frontier = Frontier::new(&dag);
        let mut memo = FailMemo::default();
        // A reshape is verified to unstick its primary gate, so the very next
        // step serves. Consecutive reshapes therefore mean the policy is
        // cycling without progress — fail rather than loop forever.
        let mut consecutive_reshapes = 0u32;
        loop {
            match self.strategy.step(&machine, &frontier, &mut memo)? {
                Step::Done => break,
                Step::Serve(served) => {
                    consecutive_reshapes = 0;
                    for s in served {
                        let node = s.node;
                        machine.serve(s.ops, frontier.op(node));
                        frontier.complete(node);
                    }
                }
                Step::Reshape(reshape) => {
                    consecutive_reshapes += 1;
                    if consecutive_reshapes > 2 {
                        return Err(CompileError::internal(
                            "router stalled: reshapes are not unsticking the frontier",
                        ));
                    }
                    let Reshape { grid, moves } = *reshape;
                    machine.commit_reshape(grid, moves);
                }
            }
        }

        let ops = machine.into_ops();
        // The reserved grid is the data region plus its corridor; in IR coords
        // that is `(data_m + 1)` columns by `(data_n + 1)` rows.
        validate_program(&ops, placed.data_m as usize + 1, placed.data_n as usize + 1)?;
        Ok(ops)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::placement::{PlacementPass, RowMajor};
    use crate::ir::logical::{LogicalOp, LogicalQubit};
    use crate::ir::physical::PhysicalOp;

    fn cnot_chain() -> Circuit {
        let mut c = Circuit::new(4);
        for (a, b) in [(0, 3), (3, 1), (1, 2), (0, 2)] {
            c.push(LogicalOp::cnot(LogicalQubit(a), LogicalQubit(b)))
                .unwrap();
        }
        c
    }

    /// A placed CNOT chain routes and validates under both strategies.
    #[test]
    fn both_strategies_route_and_validate() {
        let c = cnot_chain();
        let placed = Placed {
            data_n: 2,
            data_m: 2,
            qubits: RowMajor.place(&c, 2, 2),
        };
        let greedy = GreedyRouter::new(GreedyStrategy, 2.0)
            .route(&c, &placed)
            .unwrap();
        let one_gate = GreedyRouter::new(OneGatePerTick, 2.0)
            .route(&c, &placed)
            .unwrap();
        for r in [&greedy, &one_gate] {
            assert!(r
                .iter()
                .any(|op| matches!(op, PhysicalOp::Cnot { .. } | PhysicalOp::TeleCnot { .. })));
        }
    }
}
