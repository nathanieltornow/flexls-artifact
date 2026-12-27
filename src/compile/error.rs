//! The compilation error type.

use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CompileError {
    /// The requested patch grid is smaller than the 2x2 minimum.
    #[error(
        "patch grid must be >= 2x2 (one row + one col reserved for the corridor), got {n}x{m}"
    )]
    GridTooSmall { n: u32, m: u32 },
    /// The circuit's qubits don't fit any data shape on the patch grid.
    #[error("circuit has {qubits} qubits, doesn't fit in any data shape on a {n}x{m} patch grid")]
    DoesNotFit { qubits: u32, n: u32, m: u32 },
    /// A CNOT names the same qubit as control and target.
    #[error("CNOT control and target coincide: qubit {0}")]
    CnotSelfLoop(u32),
    /// No reshape lets the standing configuration serve a stuck frontier gate.
    #[error("no configuration serves the frontier on {n}x{m}")]
    NoConfiguration { n: u32, m: u32 },
    /// An internal invariant failed (e.g. a reshape deadlock, or the emitted
    /// program failing lattice validation) — a compiler bug or a capacity limit,
    /// not malformed input.
    #[error("{0}")]
    Internal(String),
}

impl CompileError {
    pub fn internal(msg: impl Into<String>) -> Self {
        Self::Internal(msg.into())
    }
}
