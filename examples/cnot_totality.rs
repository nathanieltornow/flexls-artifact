//! Exhaustive check: on a fully packed n x m data grid (free space = the
//! corridor only), is a single CNOT between EVERY ordered slot pair, under
//! EVERY operand-orientation combination, compilable — allowing the engine's
//! rotate fallback?
//!
//! Orientation combinations are induced by prepending H gates, which flip the
//! tracked orientation at zero rounds. A failure prints the offending case;
//! silence plus the final summary means totality holds on the tested sizes.
//!
//!     cargo run --release --example cnot_totality

use rushhour::compile::geometry::Slot;
use rushhour::compile::PlacementPass;
use rushhour::ir::logical::{LogicalOp, LogicalQubit};
use rushhour::optimize::compile_rect_with;
use rushhour::Circuit;

struct RowMajorAll;

impl PlacementPass for RowMajorAll {
    fn place(&self, circuit: &Circuit, _n: u32, m: u32) -> Vec<(LogicalQubit, Slot)> {
        (0..circuit.num_qubits())
            .map(|q| {
                (
                    LogicalQubit::new(q),
                    Slot::new((q / m) as i32, (q % m) as i32),
                )
            })
            .collect()
    }
}

fn main() {
    let mut total = 0u64;
    let mut failed = 0u64;
    for n in 1..=5u32 {
        for m in 1..=5u32 {
            let nq = n * m;
            if nq < 2 {
                continue;
            }
            for a in 0..nq {
                for b in 0..nq {
                    if a == b {
                        continue;
                    }
                    for combo in 0..4u8 {
                        let (qa, qb) = (LogicalQubit::new(a), LogicalQubit::new(b));
                        let mut gates = Vec::new();
                        if combo & 1 != 0 {
                            gates.push(LogicalOp::h(qa));
                        }
                        if combo & 2 != 0 {
                            gates.push(LogicalOp::h(qb));
                        }
                        gates.push(LogicalOp::cnot(qa, qb));
                        let circuit = Circuit::with_ops(nq, gates).unwrap();
                        total += 1;
                        if compile_rect_with(&circuit, n, m, Box::new(RowMajorAll), 2.0).is_none() {
                            failed += 1;
                            println!("FAIL {n}x{m} a={a} b={b} combo={combo}");
                        }
                    }
                }
            }
        }
    }
    println!("checked {total} packed CNOT cases, {failed} failures");
}
