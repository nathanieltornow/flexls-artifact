//! Logical Clifford+T operations over `LogicalQubit` resources.
//!
//! Durations: CNOT = 2.0, T/S (+adj) = 1.0, H/X/Z = 0.0. The T and S variants
//! carry an `adjoint` flag (no separate Tdg/Sdg variants).

use serde::{Deserialize, Serialize};
use smallvec::{smallvec, SmallVec};

use crate::ir::dag::Operation;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct LogicalQubit(pub u32);

impl LogicalQubit {
    pub const fn new(id: u32) -> Self {
        Self(id)
    }
    pub const fn id(self) -> u32 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum LogicalOp {
    Cnot {
        control: LogicalQubit,
        target: LogicalQubit,
    },
    T {
        qubit: LogicalQubit,
        adjoint: bool,
    },
    S {
        qubit: LogicalQubit,
        adjoint: bool,
    },
    H {
        qubit: LogicalQubit,
    },
    X {
        qubit: LogicalQubit,
    },
    Z {
        qubit: LogicalQubit,
    },
}

impl LogicalOp {
    pub fn cnot(control: LogicalQubit, target: LogicalQubit) -> Self {
        Self::Cnot { control, target }
    }
    pub fn t(qubit: LogicalQubit) -> Self {
        Self::T {
            qubit,
            adjoint: false,
        }
    }
    pub fn tdg(qubit: LogicalQubit) -> Self {
        Self::T {
            qubit,
            adjoint: true,
        }
    }
    pub fn s(qubit: LogicalQubit) -> Self {
        Self::S {
            qubit,
            adjoint: false,
        }
    }
    pub fn sdg(qubit: LogicalQubit) -> Self {
        Self::S {
            qubit,
            adjoint: true,
        }
    }
    pub fn h(qubit: LogicalQubit) -> Self {
        Self::H { qubit }
    }
    pub fn x(qubit: LogicalQubit) -> Self {
        Self::X { qubit }
    }
    pub fn z(qubit: LogicalQubit) -> Self {
        Self::Z { qubit }
    }
}

impl Operation for LogicalOp {
    type Resource = LogicalQubit;

    fn operands(&self) -> SmallVec<[LogicalQubit; 4]> {
        match *self {
            LogicalOp::Cnot { control, target } => smallvec![control, target],
            LogicalOp::T { qubit, .. }
            | LogicalOp::S { qubit, .. }
            | LogicalOp::H { qubit }
            | LogicalOp::X { qubit }
            | LogicalOp::Z { qubit } => smallvec![qubit],
        }
    }

    fn duration(&self) -> f64 {
        match self {
            LogicalOp::Cnot { .. } => 2.0,
            LogicalOp::T { .. } | LogicalOp::S { .. } => 1.0,
            LogicalOp::H { .. } | LogicalOp::X { .. } | LogicalOp::Z { .. } => 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cnot_operands_and_duration() {
        let op = LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1));
        assert_eq!(
            op.operands().as_slice(),
            &[LogicalQubit(0), LogicalQubit(1)]
        );
        assert_eq!(op.duration(), 2.0);
    }

    #[test]
    fn t_and_s_carry_adjoint() {
        let t = LogicalOp::tdg(LogicalQubit(3));
        assert!(matches!(t, LogicalOp::T { adjoint: true, .. }));
        assert_eq!(t.duration(), 1.0);

        let s = LogicalOp::s(LogicalQubit(0));
        assert!(matches!(s, LogicalOp::S { adjoint: false, .. }));
    }

    #[test]
    fn free_clifford_durations() {
        for op in [
            LogicalOp::h(LogicalQubit(0)),
            LogicalOp::x(LogicalQubit(0)),
            LogicalOp::z(LogicalQubit(0)),
        ] {
            assert_eq!(op.duration(), 0.0);
        }
    }

    #[test]
    fn json_roundtrip() {
        let op = LogicalOp::cnot(LogicalQubit(2), LogicalQubit(5));
        let s = serde_json::to_string(&op).unwrap();
        let back: LogicalOp = serde_json::from_str(&s).unwrap();
        assert_eq!(op, back);
    }
}
