//! `Circuit`: a logical-op sequence over a fixed qubit register.
//!
//! Owns the qubit count, so downstream code never has to pass `n_qubits`
//! separately or scrape it out of the op list. `push` rejects ops that
//! reference ids outside `0 .. num_qubits`.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ir::dag::Dag;
use crate::ir::logical::{LogicalOp, LogicalQubit};

#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("{0}")]
pub struct CircuitError(pub String);

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Circuit {
    num_qubits: u32,
    ops: Vec<LogicalOp>,
}

impl Circuit {
    pub fn new(num_qubits: u32) -> Self {
        Self {
            num_qubits,
            ops: Vec::new(),
        }
    }

    pub fn with_ops(num_qubits: u32, ops: Vec<LogicalOp>) -> Result<Self, CircuitError> {
        let mut c = Self::new(num_qubits);
        for op in ops {
            c.push(op)?;
        }
        Ok(c)
    }

    pub fn num_qubits(&self) -> u32 {
        self.num_qubits
    }

    pub fn ops(&self) -> &[LogicalOp] {
        &self.ops
    }

    pub fn len(&self) -> usize {
        self.ops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    pub fn push(&mut self, op: LogicalOp) -> Result<(), CircuitError> {
        for q in op.operands_inline() {
            if q.0 >= self.num_qubits {
                return Err(CircuitError(format!(
                    "op references qubit {} but circuit has only {} qubit(s)",
                    q.0, self.num_qubits
                )));
            }
        }
        self.ops.push(op);
        Ok(())
    }

    pub fn to_dag(&self) -> Dag<LogicalOp> {
        Dag::from_ops(self.ops.iter().cloned())
    }

    /// Drop qubits no gate touches, remapping the rest to a dense `0..k` register.
    /// A declared-but-unused qubit carries no information, so allocating a patch for
    /// it only wastes footprint and idle exposure. Returns a clone when every qubit
    /// is used.
    pub fn without_dead_qubits(&self) -> Circuit {
        let n = self.num_qubits as usize;
        let mut used = vec![false; n];
        for op in &self.ops {
            for q in op.operands_inline() {
                used[q.0 as usize] = true;
            }
        }
        let live = used.iter().filter(|&&u| u).count() as u32;
        if live == self.num_qubits {
            return self.clone();
        }
        let mut remap = vec![0u32; n];
        let mut k = 0u32;
        for (q, &u) in used.iter().enumerate() {
            if u {
                remap[q] = k;
                k += 1;
            }
        }
        let r = |q: LogicalQubit| LogicalQubit(remap[q.0 as usize]);
        let ops = self
            .ops
            .iter()
            .map(|op| match *op {
                LogicalOp::Cnot { control, target } => LogicalOp::Cnot {
                    control: r(control),
                    target: r(target),
                },
                LogicalOp::T { qubit, adjoint } => LogicalOp::T {
                    qubit: r(qubit),
                    adjoint,
                },
                LogicalOp::S { qubit, adjoint } => LogicalOp::S {
                    qubit: r(qubit),
                    adjoint,
                },
                LogicalOp::H { qubit } => LogicalOp::H { qubit: r(qubit) },
                LogicalOp::X { qubit } => LogicalOp::X { qubit: r(qubit) },
                LogicalOp::Z { qubit } => LogicalOp::Z { qubit: r(qubit) },
            })
            .collect();
        Circuit {
            num_qubits: live.max(1),
            ops,
        }
    }
}

impl LogicalOp {
    /// Inline iterator over operand qubits — avoids allocating the `SmallVec`
    /// the `Operation::operands` impl returns when we just want to walk them.
    pub fn operands_inline(&self) -> impl Iterator<Item = LogicalQubit> {
        let (a, b) = match *self {
            LogicalOp::Cnot { control, target } => (Some(control), Some(target)),
            LogicalOp::T { qubit, .. }
            | LogicalOp::S { qubit, .. }
            | LogicalOp::H { qubit }
            | LogicalOp::X { qubit }
            | LogicalOp::Z { qubit } => (Some(qubit), None),
        };
        a.into_iter().chain(b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_validates_qubit_range() {
        let mut c = Circuit::new(2);
        c.push(LogicalOp::h(LogicalQubit(1))).unwrap();
        let err = c.push(LogicalOp::h(LogicalQubit(2))).unwrap_err();
        assert!(err.0.contains("qubit 2"));
    }

    #[test]
    fn without_dead_qubits_drops_unused_and_remaps() {
        // q0 and q5 used; q1..q4, q6, q7 declared but never gated.
        let mut c = Circuit::new(8);
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(5)))
            .unwrap();
        c.push(LogicalOp::t(LogicalQubit(5))).unwrap();
        let live = c.without_dead_qubits();
        assert_eq!(live.num_qubits(), 2, "only the two used qubits survive");
        assert_eq!(
            live.ops()[0],
            LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)),
            "q0->0, q5->1 (dense, order-preserving)"
        );
        // A circuit with no dead qubits is returned unchanged.
        let mut full = Circuit::new(2);
        full.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
            .unwrap();
        assert_eq!(full.without_dead_qubits(), full);
    }

    #[test]
    fn with_ops_collects_and_validates() {
        let ops = vec![
            LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)),
            LogicalOp::t(LogicalQubit(1)),
        ];
        let c = Circuit::with_ops(2, ops).unwrap();
        assert_eq!(c.len(), 2);
        assert_eq!(c.num_qubits(), 2);
    }

    #[test]
    fn to_dag_wires_data_dependency() {
        let mut c = Circuit::new(2);
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
            .unwrap();
        c.push(LogicalOp::t(LogicalQubit(1))).unwrap();
        let dag = c.to_dag();
        assert_eq!(dag.len(), 2);
        // T on qubit 1 must depend on the CNOT that touched qubit 1.
        assert_eq!(dag.nodes()[1].preds.as_slice(), &[0]);
    }
}
