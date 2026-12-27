//! Clifford+T QASM 2.0 frontend.
//!
//! Accepts the Clifford+T basis — `h, x, z, s, sdg, t, tdg, cx` — plus a handful
//! of X-basis and X/Z-native gates that lower into it exactly: `sx, sxdg`, the
//! rotations `rx(±pi/4)`, and `y`. All of these enter through H-conjugation,
//! which is free here: an H is a zero-duration exchange of a patch's X/Z
//! boundaries, so `sx ≡ h,s,h`, `rx(π/4) ≡ h,t,h`, and `y ≡ z,x` (up to a global
//! phase) cost exactly the same as their Z-basis counterparts in lattice
//! surgery. The `OPENQASM 2.0;` / `include` / `qreg` preamble and the `creg`,
//! `barrier`, `measure`, `reset` statements are ignored (we have no classical
//! IR). Any other gate (`rz`, `ccx`, `cz`, `u`, …), and any `rx` angle other
//! than `±pi/4`, is rejected: circuits must be decomposed to this basis before
//! they reach the compiler.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use thiserror::Error;

use crate::ir::circuit::{Circuit, CircuitError};
use crate::ir::logical::{LogicalOp, LogicalQubit};

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum QasmError {
    #[error("io error reading {path}: {msg}")]
    Io { path: String, msg: String },
    #[error("malformed QASM: {0}")]
    Parse(String),
    #[error("gate `{gate}` is not in the supported basis (h, x, y, z, s, sdg, sx, sxdg, t, tdg, rx(±pi/4), cx); decompose it first")]
    UnsupportedGate { gate: String },
    #[error("rx angle `{angle}` is not ±pi/4; only ±pi/4 rotations lower to Clifford+T here")]
    UnsupportedAngle { angle: String },
    #[error("circuit conversion failed: {0}")]
    Conversion(String),
}

impl From<CircuitError> for QasmError {
    fn from(e: CircuitError) -> Self {
        QasmError::Conversion(e.0)
    }
}

pub fn parse_qasm_file(path: &Path) -> Result<Circuit, QasmError> {
    let src = fs::read_to_string(path).map_err(|e| QasmError::Io {
        path: path.display().to_string(),
        msg: e.to_string(),
    })?;
    parse_qasm(&src)
}

/// Parse a Clifford+T QASM 2.0 string into a [`Circuit`].
///
/// Multiple `qreg`s are concatenated into one flat qubit index space in
/// declaration order. `measure` / `reset` / `barrier` / `creg` are dropped.
pub fn parse_qasm(input: &str) -> Result<Circuit, QasmError> {
    // Register name -> (flat offset, size).
    let mut regs: HashMap<String, (u32, u32)> = HashMap::new();
    let mut total: u32 = 0;
    let mut ops: Vec<LogicalOp> = Vec::new();

    for stmt in statements(input) {
        let head = stmt.split_whitespace().next().unwrap_or("");
        // Gate name carries no whitespace; a parametric gate keeps its `(...)`
        // attached (e.g. `rz(0.5)`), which `base` strips for the error message.
        let base = head.split('(').next().unwrap_or(head);
        let rest = stmt[head.len()..].trim();
        match base {
            "OPENQASM" | "include" | "creg" | "barrier" | "measure" | "reset" => {}
            "qreg" => {
                let (name, size) = parse_ref(rest)?;
                regs.insert(name, (total, size));
                total += size;
            }
            "h" | "x" | "z" | "s" | "sdg" | "t" | "tdg" => {
                let q = one_qubit(rest, &regs)?;
                ops.push(match base {
                    "h" => LogicalOp::h(q),
                    "x" => LogicalOp::x(q),
                    "z" => LogicalOp::z(q),
                    "s" => LogicalOp::s(q),
                    "sdg" => LogicalOp::sdg(q),
                    "t" => LogicalOp::t(q),
                    "tdg" => LogicalOp::tdg(q),
                    _ => unreachable!(),
                });
            }
            // X-basis phase/T gates enter by H-conjugation; H is a free boundary
            // flip, so `sqrt(X) ≡ h,s,h` and `rx(π/4) ≡ h,t,h` are cost-exact.
            "sx" | "sxdg" => {
                let q = one_qubit(rest, &regs)?;
                let inner = if base == "sx" {
                    LogicalOp::s(q)
                } else {
                    LogicalOp::sdg(q)
                };
                ops.extend([LogicalOp::h(q), inner, LogicalOp::h(q)]);
            }
            "rx" => {
                let q = one_qubit(rest, &regs)?;
                // Only the ±π/4 rotations lower to a single T/Tdg; the angle text
                // is taken verbatim from the source (`(pi/4)` / `(-pi/4)`).
                let angle = head[base.len()..]
                    .trim()
                    .trim_start_matches('(')
                    .trim_end_matches(')')
                    .replace(char::is_whitespace, "");
                let inner = match angle.as_str() {
                    "pi/4" => LogicalOp::t(q),
                    "-pi/4" => LogicalOp::tdg(q),
                    _ => return Err(QasmError::UnsupportedAngle { angle }),
                };
                ops.extend([LogicalOp::h(q), inner, LogicalOp::h(q)]);
            }
            // Y = Z·X up to a global phase, which is unobservable here.
            "y" => {
                let q = one_qubit(rest, &regs)?;
                ops.extend([LogicalOp::z(q), LogicalOp::x(q)]);
            }
            "cx" => {
                let (c, t) = two_qubits(rest, &regs)?;
                ops.push(LogicalOp::cnot(c, t));
            }
            other => {
                return Err(QasmError::UnsupportedGate {
                    gate: other.to_string(),
                });
            }
        }
    }

    let mut circuit = Circuit::new(total);
    for op in ops {
        circuit.push(op)?;
    }
    Ok(circuit)
}

/// Strip `//` comments and split into `;`-terminated statements.
fn statements(input: &str) -> Vec<String> {
    let mut joined = String::new();
    for line in input.lines() {
        joined.push_str(line.split("//").next().unwrap_or(""));
        joined.push(' ');
    }
    joined
        .split(';')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Parse a `name[number]` reference into `(name, number)`.
fn parse_ref(tok: &str) -> Result<(String, u32), QasmError> {
    let tok = tok.trim();
    let open = tok
        .find('[')
        .ok_or_else(|| QasmError::Parse(format!("expected `name[index]`, got `{tok}`")))?;
    let close = tok
        .find(']')
        .ok_or_else(|| QasmError::Parse(format!("unterminated `[` in `{tok}`")))?;
    let name = tok[..open].trim().to_string();
    let num = tok[open + 1..close]
        .trim()
        .parse::<u32>()
        .map_err(|_| QasmError::Parse(format!("bad index in `{tok}`")))?;
    Ok((name, num))
}

/// Resolve a `name[index]` operand to its flat qubit index.
fn resolve(tok: &str, regs: &HashMap<String, (u32, u32)>) -> Result<LogicalQubit, QasmError> {
    let (name, idx) = parse_ref(tok)?;
    let (offset, size) = regs
        .get(&name)
        .ok_or_else(|| QasmError::Parse(format!("unknown register `{name}`")))?;
    if idx >= *size {
        return Err(QasmError::Parse(format!(
            "index {idx} out of range for `{name}[{size}]`"
        )));
    }
    Ok(LogicalQubit(offset + idx))
}

fn operands(
    rest: &str,
    regs: &HashMap<String, (u32, u32)>,
) -> Result<Vec<LogicalQubit>, QasmError> {
    rest.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|tok| resolve(tok, regs))
        .collect()
}

fn one_qubit(rest: &str, regs: &HashMap<String, (u32, u32)>) -> Result<LogicalQubit, QasmError> {
    let ops = operands(rest, regs)?;
    match ops.as_slice() {
        [q] => Ok(*q),
        _ => Err(QasmError::Parse(format!(
            "expected 1 qubit, got {}",
            ops.len()
        ))),
    }
}

fn two_qubits(
    rest: &str,
    regs: &HashMap<String, (u32, u32)>,
) -> Result<(LogicalQubit, LogicalQubit), QasmError> {
    let ops = operands(rest, regs)?;
    match ops.as_slice() {
        [a, b] => Ok((*a, *b)),
        _ => Err(QasmError::Parse(format!(
            "expected 2 qubits, got {}",
            ops.len()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_minimal_circuit() {
        let src = r#"
            OPENQASM 2.0;
            include "qelib1.inc";
            qreg q[3];
            cx q[0], q[1];
            t q[2];
            tdg q[1];
            h q[0];
        "#;
        let circuit = parse_qasm(src).unwrap();
        let ops = circuit.ops();
        assert_eq!(ops.len(), 4);
        assert_eq!(ops[0], LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)));
        assert_eq!(ops[1], LogicalOp::t(LogicalQubit(2)));
        assert_eq!(ops[2], LogicalOp::tdg(LogicalQubit(1)));
        assert_eq!(ops[3], LogicalOp::h(LogicalQubit(0)));
    }

    #[test]
    fn drops_measure_reset_and_barrier() {
        let src = r#"
            OPENQASM 2.0;
            qreg q[2];
            creg c[2];
            x q[0];
            barrier q[0], q[1];
            measure q[0] -> c[0];
            reset q[1];
            z q[1];
        "#;
        let circuit = parse_qasm(src).unwrap();
        let ops = circuit.ops();
        assert_eq!(ops.len(), 2);
        assert_eq!(ops[0], LogicalOp::x(LogicalQubit(0)));
        assert_eq!(ops[1], LogicalOp::z(LogicalQubit(1)));
    }

    #[test]
    fn multiple_qregs_get_flat_offsets() {
        let src = r#"
            OPENQASM 2.0;
            qreg a[2];
            qreg b[3];
            cx a[0], b[2];
        "#;
        let circuit = parse_qasm(src).unwrap();
        assert_eq!(circuit.num_qubits(), 5);
        assert_eq!(
            circuit.ops()[0],
            LogicalOp::cnot(LogicalQubit(0), LogicalQubit(4))
        );
    }

    #[test]
    fn all_cliffordt_gates_parsed() {
        let src = r#"
            OPENQASM 2.0;
            qreg q[2];
            h q[0]; x q[0]; z q[0]; s q[0]; sdg q[0]; t q[0]; tdg q[0]; cx q[0], q[1];
        "#;
        let circuit = parse_qasm(src).unwrap();
        assert_eq!(circuit.ops().len(), 8);
    }

    #[test]
    fn sx_lowers_to_h_s_h() {
        let src = "OPENQASM 2.0;\nqreg q[1];\nsx q[0];";
        let ops = parse_qasm(src).unwrap().ops().to_vec();
        assert_eq!(
            ops,
            vec![
                LogicalOp::h(LogicalQubit(0)),
                LogicalOp::s(LogicalQubit(0)),
                LogicalOp::h(LogicalQubit(0)),
            ]
        );
    }

    #[test]
    fn sxdg_lowers_to_h_sdg_h() {
        let src = "OPENQASM 2.0;\nqreg q[1];\nsxdg q[0];";
        let ops = parse_qasm(src).unwrap().ops().to_vec();
        assert_eq!(
            ops,
            vec![
                LogicalOp::h(LogicalQubit(0)),
                LogicalOp::sdg(LogicalQubit(0)),
                LogicalOp::h(LogicalQubit(0)),
            ]
        );
    }

    #[test]
    fn rx_pi_over_4_lowers_to_h_t_h() {
        let src = "OPENQASM 2.0;\nqreg q[1];\nrx(pi/4) q[0];";
        let ops = parse_qasm(src).unwrap().ops().to_vec();
        assert_eq!(
            ops,
            vec![
                LogicalOp::h(LogicalQubit(0)),
                LogicalOp::t(LogicalQubit(0)),
                LogicalOp::h(LogicalQubit(0)),
            ]
        );
    }

    #[test]
    fn rx_neg_pi_over_4_lowers_to_h_tdg_h() {
        let src = "OPENQASM 2.0;\nqreg q[1];\nrx(-pi/4) q[0];";
        let ops = parse_qasm(src).unwrap().ops().to_vec();
        assert_eq!(
            ops,
            vec![
                LogicalOp::h(LogicalQubit(0)),
                LogicalOp::tdg(LogicalQubit(0)),
                LogicalOp::h(LogicalQubit(0)),
            ]
        );
    }

    #[test]
    fn rejects_non_pi_over_4_rx() {
        let src = "OPENQASM 2.0;\nqreg q[1];\nrx(0.5) q[0];";
        match parse_qasm(src) {
            Err(QasmError::UnsupportedAngle { angle }) => assert_eq!(angle, "0.5"),
            other => panic!("expected UnsupportedAngle, got {other:?}"),
        }
    }

    #[test]
    fn y_lowers_to_z_x() {
        let src = "OPENQASM 2.0;\nqreg q[1];\ny q[0];";
        let ops = parse_qasm(src).unwrap().ops().to_vec();
        assert_eq!(
            ops,
            vec![LogicalOp::z(LogicalQubit(0)), LogicalOp::x(LogicalQubit(0))]
        );
    }

    #[test]
    fn skips_barrier_and_measure_around_taco_gates() {
        let src = r#"
            OPENQASM 2.0;
            qreg q[2];
            creg c[2];
            sx q[0];
            barrier q[0], q[1];
            measure q[0] -> c[0];
            rx(pi/4) q[1];
        "#;
        let ops = parse_qasm(src).unwrap().ops().to_vec();
        assert_eq!(
            ops,
            vec![
                LogicalOp::h(LogicalQubit(0)),
                LogicalOp::s(LogicalQubit(0)),
                LogicalOp::h(LogicalQubit(0)),
                LogicalOp::h(LogicalQubit(1)),
                LogicalOp::t(LogicalQubit(1)),
                LogicalOp::h(LogicalQubit(1)),
            ]
        );
    }

    #[test]
    fn rejects_non_cliffordt_gates() {
        for (src, gate) in [
            ("OPENQASM 2.0;\nqreg q[1];\nrz(0.5) q[0];", "rz"),
            ("OPENQASM 2.0;\nqreg q[3];\nccx q[0], q[1], q[2];", "ccx"),
            ("OPENQASM 2.0;\nqreg q[2];\ncz q[0], q[1];", "cz"),
        ] {
            match parse_qasm(src) {
                Err(QasmError::UnsupportedGate { gate: g }) => assert_eq!(g, gate),
                other => panic!("expected UnsupportedGate({gate}), got {other:?}"),
            }
        }
    }

    #[test]
    fn rejects_out_of_range_index() {
        let src = "OPENQASM 2.0;\nqreg q[2];\nh q[5];";
        assert!(matches!(parse_qasm(src), Err(QasmError::Parse(_))));
    }
}
