//! Translation validation: a compiled program must realize its input circuit.
//!
//! Two layers:
//!
//! 1. **Replay**: re-run ops through a fresh [`LatticeState`]. Establishes
//!    structural validity (occupancy, corridor connectivity, slide
//!    footprints, ancilla lifecycles) independently of whatever live state
//!    the compiler used while emitting.
//! 2. **Lift & compare**: track the patch <-> qubit bijection through
//!    `Alloc` and `Reconfigure`; map each gate back to its logical
//!    equivalent; project per-qubit sequences from both the input DAG and
//!    the lifted sequence and compare.

use std::collections::HashMap;

use thiserror::Error;

use crate::ir::dag::Dag;
use crate::ir::logical::{LogicalOp, LogicalQubit};
use crate::ir::physical::{PhysicalOp, PhysicalQubit};
use crate::ir::state::{LatticeState, Rigor};

#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("{0}")]
pub struct CertificationError(pub String);

impl CertificationError {
    fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

pub fn certify(
    ops: &[PhysicalOp],
    circuit: &Dag<LogicalOp>,
    lattice_n: usize,
    lattice_m: usize,
    rigor: Rigor,
) -> Result<(), CertificationError> {
    replay(ops, lattice_n, lattice_m, rigor)?;
    let lifted = lift(ops)?;
    compare_projections(circuit, &lifted)
}

fn replay(
    ops: &[PhysicalOp],
    lattice_n: usize,
    lattice_m: usize,
    rigor: Rigor,
) -> Result<(), CertificationError> {
    let mut state = LatticeState::with_rigor(lattice_n, lattice_m, rigor)
        .map_err(|e| CertificationError::new(format!("certify: cannot init replay state: {e}")))?;
    for (i, op) in ops.iter().enumerate() {
        state.apply(op).map_err(|e| {
            CertificationError::new(format!("replay failed at op {i} ({op:?}): {e}"))
        })?;
    }
    Ok(())
}

fn lift(ops: &[PhysicalOp]) -> Result<Vec<LogicalOp>, CertificationError> {
    let mut at: HashMap<PhysicalQubit, LogicalQubit> = HashMap::new();
    let mut lifted: Vec<LogicalOp> = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        match op {
            PhysicalOp::Alloc { qubit, patch, .. } => {
                if at.contains_key(patch) || at.values().any(|q| q == qubit) {
                    return Err(CertificationError::new(format!(
                        "op {i}: duplicate alloc of qubit {} at ({}, {})",
                        qubit.0, patch.x, patch.y
                    )));
                }
                at.insert(*patch, *qubit);
            }
            PhysicalOp::Free { patch } => {
                at.remove(patch);
            }
            PhysicalOp::Reconfigure { moves } => {
                let mut relocated: Vec<(PhysicalQubit, LogicalQubit)> = Vec::new();
                for &(src, dir) in moves {
                    let (dx, dy) = dir.offset();
                    let dest = PhysicalQubit::new(src.x + dx, src.y + dy);
                    if let Some(q) = at.remove(&src) {
                        relocated.push((dest, q));
                    }
                }
                for (dest, q) in relocated {
                    at.insert(dest, q);
                }
            }
            PhysicalOp::Cnot {
                control, target, ..
            }
            | PhysicalOp::TeleCnot {
                control, target, ..
            } => {
                let c = data_at(&at, *control, i)?;
                let t = data_at(&at, *target, i)?;
                lifted.push(LogicalOp::cnot(c, t));
            }
            PhysicalOp::H { patch } => lifted.push(LogicalOp::h(data_at(&at, *patch, i)?)),
            PhysicalOp::X { patch } => lifted.push(LogicalOp::x(data_at(&at, *patch, i)?)),
            PhysicalOp::Z { patch } => lifted.push(LogicalOp::z(data_at(&at, *patch, i)?)),
            PhysicalOp::T {
                target, adjoint, ..
            } => {
                let q = data_at(&at, *target, i)?;
                lifted.push(LogicalOp::T {
                    qubit: q,
                    adjoint: *adjoint,
                });
            }
            PhysicalOp::S {
                target, adjoint, ..
            } => {
                let q = data_at(&at, *target, i)?;
                lifted.push(LogicalOp::S {
                    qubit: q,
                    adjoint: *adjoint,
                });
            }
            // Rotate is a logical identity (only the boundary orientation
            // turns); Bell preparation carries no logical action either.
            PhysicalOp::CultivateMagic { .. }
            | PhysicalOp::PrepareY { .. }
            | PhysicalOp::MeasureY { .. }
            | PhysicalOp::Rotate { .. }
            | PhysicalOp::BellPrep { .. }
            | PhysicalOp::Move { .. } => {}
        }
    }
    Ok(lifted)
}

fn data_at(
    at: &HashMap<PhysicalQubit, LogicalQubit>,
    p: PhysicalQubit,
    i: usize,
) -> Result<LogicalQubit, CertificationError> {
    at.get(&p).copied().ok_or_else(|| {
        CertificationError::new(format!("op {i}: no data qubit at ({}, {})", p.x, p.y))
    })
}

fn compare_projections(
    circuit: &Dag<LogicalOp>,
    lifted: &[LogicalOp],
) -> Result<(), CertificationError> {
    let mut expected: HashMap<LogicalQubit, Vec<LogicalOp>> = HashMap::new();
    let mut actual: HashMap<LogicalQubit, Vec<LogicalOp>> = HashMap::new();
    for node in circuit.topo() {
        for q in node.op.operands_inline() {
            expected.entry(q).or_default().push(node.op);
        }
    }
    for op in lifted {
        for q in op.operands_inline() {
            actual.entry(q).or_default().push(*op);
        }
    }
    let mut qubits: std::collections::BTreeSet<LogicalQubit> = expected.keys().copied().collect();
    qubits.extend(actual.keys().copied());
    for q in qubits {
        let exp = expected.get(&q).cloned().unwrap_or_default();
        let act = actual.get(&q).cloned().unwrap_or_default();
        if exp != act {
            return Err(CertificationError::new(format!(
                "qubit {}: lifted op sequence diverges from circuit; expected {:?}, got {:?}",
                q.0, exp, act
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::compile;
    use crate::ir::circuit::Circuit;
    use crate::ir::logical::LogicalQubit;
    use crate::ir::state::Rigor;

    #[test]
    fn certifies_empty_circuit() {
        let c = Circuit::new(4);
        let result = compile(&c, 3, 3).unwrap();
        certify(
            &result,
            &c.to_dag(),
            crate::eval::lattice_extent(&result).0,
            crate::eval::lattice_extent(&result).1,
            Rigor::Boundary,
        )
        .unwrap();
    }

    #[test]
    fn certifies_single_h() {
        let mut c = Circuit::new(4);
        c.push(LogicalOp::h(LogicalQubit(0))).unwrap();
        let result = compile(&c, 3, 3).unwrap();
        certify(
            &result,
            &c.to_dag(),
            crate::eval::lattice_extent(&result).0,
            crate::eval::lattice_extent(&result).1,
            Rigor::Boundary,
        )
        .unwrap();
    }

    #[test]
    fn certifies_single_cnot() {
        let mut c = Circuit::new(4);
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(3)))
            .unwrap();
        let result = compile(&c, 3, 3).unwrap();
        certify(
            &result,
            &c.to_dag(),
            crate::eval::lattice_extent(&result).0,
            crate::eval::lattice_extent(&result).1,
            Rigor::Boundary,
        )
        .unwrap();
    }

    #[test]
    fn certifies_single_t() {
        let mut c = Circuit::new(4);
        c.push(LogicalOp::t(LogicalQubit(2))).unwrap();
        let result = compile(&c, 3, 3).unwrap();
        certify(
            &result,
            &c.to_dag(),
            crate::eval::lattice_extent(&result).0,
            crate::eval::lattice_extent(&result).1,
            Rigor::Boundary,
        )
        .unwrap();
    }

    #[test]
    fn certifies_mixed_clifford_t() {
        let mut c = Circuit::new(4);
        c.push(LogicalOp::h(LogicalQubit(0))).unwrap();
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
            .unwrap();
        c.push(LogicalOp::t(LogicalQubit(1))).unwrap();
        c.push(LogicalOp::cnot(LogicalQubit(2), LogicalQubit(3)))
            .unwrap();
        let result = compile(&c, 3, 3).unwrap();
        certify(
            &result,
            &c.to_dag(),
            crate::eval::lattice_extent(&result).0,
            crate::eval::lattice_extent(&result).1,
            Rigor::Boundary,
        )
        .unwrap();
    }

    #[test]
    fn rejects_dropped_gate() {
        let mut c = Circuit::new(4);
        c.push(LogicalOp::h(LogicalQubit(0))).unwrap();
        let result = compile(&c, 3, 3).unwrap();
        // Manually drop the H from the emitted ops.
        let mut ops = result.clone();
        ops.retain(|op| !matches!(op, PhysicalOp::H { .. }));
        let err = certify(
            &ops,
            &c.to_dag(),
            crate::eval::lattice_extent(&result).0,
            crate::eval::lattice_extent(&result).1,
            Rigor::Boundary,
        )
        .unwrap_err();
        assert!(err.0.contains("diverges from circuit"));
    }
}
