//! The compile driver: wire the four passes and produce the compiled program.
//!
//! A [`Pipeline`] holds one pass per stage and runs them in order —
//! [architecture](crate::compile::arch) picks the grid bound,
//! [layout](crate::compile::layout::LayoutPass) carves the data region,
//! [placement](crate::compile::placement::PlacementPass) binds qubits to slots, and
//! [routing](crate::compile::routing::RoutingPass) serves the placed circuit and
//! lowers it to physical ops. [`compile_select`] builds a pipeline from selectors;
//! the bench harness reaches it through the [`compile_plan`]/[`compile`] shims for a
//! fixed grid. This module also holds the two guards that bracket a compile —
//! [`reject_self_loops`] up front and [`validate_program`] at the end.

use crate::arch::LogicalArch;
use crate::compile::arch::{Arch, Bound};
use crate::compile::compiler::CompilePlan;
use crate::compile::error::CompileError;
use crate::compile::layout::{Compact, LayoutPass};
use crate::compile::placement::{Placed, PlacementPass};
use crate::compile::routing::RoutingPass;
use crate::ir::circuit::Circuit;
use crate::ir::logical::LogicalOp;
use crate::ir::physical::PhysicalOp;
use crate::ir::state::LatticeState;

/// One pass per stage, run in order. Construct it with any combination of passes —
/// the selectors and [`compile_select`] are conveniences over this.
pub struct Pipeline {
    pub arch: Arch,
    pub layout: Box<dyn LayoutPass>,
    pub placement: Box<dyn PlacementPass>,
    pub routing: Box<dyn RoutingPass>,
}

impl Pipeline {
    /// Run the four passes. Returns the resolved [`LogicalArch`] alongside the
    /// compiled program — a fixed grid reports its own size, the unbounded target
    /// reports the patches actually used.
    pub fn compile(
        &self,
        circuit: &Circuit,
    ) -> Result<(LogicalArch, Vec<PhysicalOp>), CompileError> {
        self.layout.validate()?;
        let nq = circuit.num_qubits();
        let bound = self.arch.bound()?;
        let floorplan = self
            .layout
            .floorplan(nq, bound)
            .ok_or(CompileError::DoesNotFit {
                qubits: nq,
                n: bound.max_n,
                m: bound.max_m,
            })?;
        let placed = Placed {
            data_n: floorplan.data_n,
            data_m: floorplan.data_m,
            qubits: self
                .placement
                .place(circuit, floorplan.data_n, floorplan.data_m),
        };
        let ops = self.routing.route(circuit, &placed)?;
        let arch = report(&bound, placed.data_n + 1, placed.data_m + 1);
        Ok((arch, ops))
    }
}

/// Build a [`Pipeline`] from a grid `arch`, a `layout` pass, and the `plan`'s
/// placement + routing selectors, and run it.
pub fn compile_select(
    circuit: &Circuit,
    arch: Arch,
    layout: Box<dyn LayoutPass>,
    plan: CompilePlan,
) -> Result<(LogicalArch, Vec<PhysicalOp>), CompileError> {
    Pipeline {
        arch,
        layout,
        placement: plan.placement.build(),
        routing: plan.strategy.build_with(plan.cult_rounds),
    }
    .compile(circuit)
}

/// The [`LogicalArch`] a compile reports: a fixed grid reports its bound; the
/// unbounded target reports the patches the layout actually used (data region
/// plus its corridor).
fn report(bound: &Bound, patches_n: u32, patches_m: u32) -> LogicalArch {
    if bound.fixed {
        LogicalArch {
            n: bound.max_n,
            m: bound.max_m,
            d: bound.d,
        }
    } else {
        LogicalArch {
            n: patches_n,
            m: patches_m,
            d: bound.d,
        }
    }
}

/// Compile on a fixed `n x m` patch grid under `plan`. The bench harness compiles
/// per chip-derived grid this way.
pub fn compile_plan(
    circuit: &Circuit,
    n: u32,
    m: u32,
    plan: CompilePlan,
) -> Result<Vec<PhysicalOp>, CompileError> {
    compile_select(circuit, Arch::Grid { n, m }, Box::new(Compact), plan).map(|(_, ops)| ops)
}

/// Compile on a fixed `n x m` patch grid under the default plan.
pub fn compile(circuit: &Circuit, n: u32, m: u32) -> Result<Vec<PhysicalOp>, CompileError> {
    compile_plan(circuit, n, m, CompilePlan::default())
}

/// Final self-check: the finished program must replay cleanly on a fresh
/// lattice at full boundary rigor. The router reasons only about the slide
/// grid; this confirms the emitted ops are physically valid — corridors
/// connected and on the correct X/Z boundaries, operands present, no
/// collisions — before they are handed back.
pub(crate) fn validate_program(
    ops: &[PhysicalOp],
    lattice_n: usize,
    lattice_m: usize,
) -> Result<(), CompileError> {
    let mut state = LatticeState::strict(lattice_n, lattice_m)
        .map_err(|e| CompileError::internal(format!("failed to initialize lattice state: {e}")))?;
    for op in ops {
        state.apply(op).map_err(|e| {
            CompileError::internal(format!("lattice state rejected emitted op: {e}"))
        })?;
    }
    Ok(())
}

/// Reject a degenerate CNOT whose control and target are the same qubit — it has
/// no two-qubit boundary to merge, so it can never be routed.
pub(crate) fn reject_self_loops(circuit: &Circuit) -> Result<(), CompileError> {
    for op in circuit.ops() {
        if let LogicalOp::Cnot { control, target } = op {
            if control == target {
                return Err(CompileError::CnotSelfLoop(control.0));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::layout::Moat;
    use crate::compile::PlacementKind;
    use crate::ir::logical::LogicalQubit;

    fn linear_cnot_chain(nq: u32) -> Circuit {
        let mut c = Circuit::new(nq);
        for q in 0..nq.saturating_sub(1) {
            c.push(LogicalOp::cnot(LogicalQubit(q), LogicalQubit(q + 1)))
                .unwrap();
        }
        c
    }

    fn plan(placement: PlacementKind) -> CompilePlan {
        CompilePlan {
            placement,
            ..CompilePlan::default()
        }
    }

    #[test]
    fn free_compact_compiles_on_a_near_square_grid() {
        let c = linear_cnot_chain(4);
        let (arch, _) =
            compile_select(&c, Arch::Free, Box::new(Compact), CompilePlan::default()).unwrap();
        assert_eq!((arch.n, arch.m), (3, 3));
    }

    #[test]
    fn chip_reports_the_derived_grid() {
        let c = linear_cnot_chain(9);
        let (arch, _) = compile_select(
            &c,
            Arch::Chip {
                width: 40,
                height: 32,
                d: 3,
            },
            Box::new(Compact),
            CompilePlan::default(),
        )
        .unwrap();
        let phys = crate::arch::PhysicalArch::new(40, 32).unwrap();
        assert_eq!(arch, crate::arch::derive_logical(&phys, 3).unwrap());
    }

    #[test]
    fn moat_routes_under_either_placement() {
        // A free-cell layout compiles whether the placement targets its lanes or
        // fills row-major (the ablation override).
        let c = linear_cnot_chain(9);
        for placement in [PlacementKind::RowMajor, PlacementKind::InteractionAware] {
            let (_, ops) = compile_select(
                &c,
                Arch::Free,
                Box::new(Moat { stride: 2 }),
                plan(placement),
            )
            .unwrap();
            assert!(!ops.is_empty());
        }
    }

    #[test]
    fn self_loop_is_rejected() {
        let mut c = Circuit::new(2);
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(0)))
            .unwrap();
        let err =
            compile_select(&c, Arch::Free, Box::new(Compact), CompilePlan::default()).unwrap_err();
        assert!(matches!(err, CompileError::CnotSelfLoop(0)));
    }

    #[test]
    fn reject_self_loops_flags_a_degenerate_cnot() {
        let mut c = Circuit::new(2);
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(0)))
            .unwrap();
        assert!(matches!(
            reject_self_loops(&c),
            Err(CompileError::CnotSelfLoop(0))
        ));
    }

    #[test]
    fn reject_self_loops_passes_a_real_cnot() {
        let mut c = Circuit::new(2);
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
            .unwrap();
        assert!(reject_self_loops(&c).is_ok());
    }
}
