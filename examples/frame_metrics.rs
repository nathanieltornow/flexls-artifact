//! Measure the weight-≤2 frame pass (Phase 1) across a benchmark suite.
//!
//!   cargo run --release --example frame_metrics -- benchmarks/suite/paper.toml
//!
//! For every circuit: the dependency floor before and after the rewrite
//! (honest durations — CNOT/T/S/rotations = 1 round, frame-tracked H/X/Z =
//! 0), the T-depth bound of the rewritten program (T-only chain — the limit
//! no execution can beat), and the pass statistics (weight-2 hit rate,
//! partial-flush pressure). No compilation or routing runs; this prices the
//! *rewrite*, not a schedule.

use std::path::{Path, PathBuf};

use rushhour::bench::load_manifest;
use rushhour::ir::frame::{frame_floor, frame_pass_capped, FrameOp};
use rushhour::ir::logical::LogicalOp;
use rushhour::qasm::parse_qasm;

fn t_depth(ops: &[FrameOp], n: usize) -> f64 {
    let mut ready = vec![0.0f64; n];
    let mut latest = 0.0f64;
    for op in ops {
        let (qs, d): (Vec<usize>, f64) = match *op {
            FrameOp::Rot1 { q, .. } => (vec![q.id() as usize], 1.0),
            FrameOp::Rot2 { a, b, .. } => (vec![a.id() as usize, b.id() as usize], 1.0),
            FrameOp::RotN { x, z, .. } => {
                let sup = x | z;
                ((0..128).filter(|j| sup & (1u128 << j) != 0).collect(), 1.0)
            }
            FrameOp::Op(LogicalOp::T { qubit, .. }) => (vec![qubit.id() as usize], 1.0),
            FrameOp::Op(LogicalOp::Cnot { control, target }) => {
                (vec![control.id() as usize, target.id() as usize], 0.0)
            }
            FrameOp::Op(LogicalOp::S { qubit, .. })
            | FrameOp::Op(LogicalOp::H { qubit })
            | FrameOp::Op(LogicalOp::X { qubit })
            | FrameOp::Op(LogicalOp::Z { qubit }) => (vec![qubit.id() as usize], 0.0),
        };
        let start = qs.iter().map(|&q| ready[q]).fold(0.0f64, f64::max);
        let fin = start + d;
        for &q in &qs {
            ready[q] = fin;
        }
        latest = latest.max(fin);
    }
    latest
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let manifest = load_manifest(Path::new(&args[0])).map_err(|e| e.to_string())?;
    let root = PathBuf::from(
        std::env::var("CIRCUIT_ROOT").unwrap_or_else(|_| manifest.circuit_root.clone()),
    );
    println!(
        "{:<20} {:>9} {:>7} {:>7} {:>7} {:>7} {:>8} {:>9} {:>6}",
        "circuit", "floor", "gain@2", "gain@3", "gain@4", "gain@N", "fold@N", "t_depth@N", "w<=2%"
    );
    let mut gains: Vec<Vec<f64>> = vec![Vec::new(); 5];
    for spec in &manifest.circuits {
        let src = std::fs::read_to_string(root.join(&spec.path)).map_err(|e| e.to_string())?;
        let circuit = parse_qasm(&src)
            .map_err(|e| e.to_string())?
            .without_dead_qubits();
        let n = circuit.num_qubits() as usize;
        let orig: Vec<FrameOp> = circuit.ops().iter().map(|&o| FrameOp::Op(o)).collect();
        let before = frame_floor(&orig, n);
        let caps = [2u32, 3, 4, 128];
        let mut row = Vec::new();
        let mut tdn = 0.0;
        let mut w2share = 0.0;
        let mut fold = 0.0;
        for (i, &cap) in caps.iter().enumerate() {
            let (rewritten, st) = frame_pass_capped(&circuit, cap);
            let after = frame_floor(&rewritten, n);
            row.push(before / after);
            gains[i].push(before / after);
            if cap == 128 {
                tdn = t_depth(&rewritten, n);
                let m = (st.rot1 + st.rot2 + st.rotn).max(1);
                w2share = 100.0 * (st.rot1 + st.rot2) as f64 / m as f64;
                // Full-PBC reading: the terminal frame folds into the final
                // measurements; price the program up to the last rotation.
                let last_rot = rewritten
                    .iter()
                    .rposition(|o| !matches!(o, FrameOp::Op(_)))
                    .map(|i| i + 1)
                    .unwrap_or(rewritten.len());
                fold = before / frame_floor(&rewritten[..last_rot], n);
            }
        }
        gains[4].push(fold);
        println!(
            "{:<20} {:>9.0} {:>6.2}x {:>6.2}x {:>6.2}x {:>6.2}x {:>7.2}x {:>9.0} {:>5.1}%",
            spec.name, before, row[0], row[1], row[2], row[3], fold, tdn, w2share,
        );
    }
    for (i, cap) in ["2", "3", "4", "N", "N+fold"].iter().enumerate() {
        let g = &gains[i];
        let gm = (g.iter().map(|x| x.ln()).sum::<f64>() / g.len() as f64).exp();
        println!("geomean floor gain @cap {cap}: {gm:.3}x");
    }
    Ok(())
}
