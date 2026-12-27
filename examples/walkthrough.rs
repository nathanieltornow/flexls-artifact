//! Compile the paper's walkthrough example and print the REAL schedule.
//!
//! 4x6 data region (23 qubits, one free cell at (1,3)), corridor row/col.
//! Actors pinned: a=(1,1) buried, b=(0,3), c=(1,4), h=(3,5); the other 19
//! qubits are anonymous filler. Program:
//!
//!   t b; cx b,c; cx c,h; t a;
//!
//! Chained through shared qubits so the mechanisms fire in sequence. Prints
//! every physical op with its ASAP start/end from the canonical Clock.
//!
//!   cargo run --release --example walkthrough

use rushhour::compile::geometry::Slot;
use rushhour::compile::PlacementPass;
use rushhour::ir::clock::Clock;
use rushhour::ir::dag::Operation;
use rushhour::ir::logical::{LogicalOp, LogicalQubit};
use rushhour::ir::physical::PhysicalOp;
use rushhour::optimize::compile_rect_with;
use rushhour::util::fabric_qubits;
use rushhour::viz::{render_svg, VizOptions};
use rushhour::Circuit;

const N: u32 = 4; // data rows
const M: u32 = 6; // data cols
const FREE: (i32, i32) = (1, 3);
const ACTORS: [(&str, u32, (i32, i32)); 4] = [
    ("a", 0, (1, 1)),
    ("b", 1, (0, 3)),
    ("c", 2, (1, 4)),
    ("h", 3, (3, 5)),
];

struct Pinned;

impl PlacementPass for Pinned {
    fn place(&self, circuit: &Circuit, data_n: u32, data_m: u32) -> Vec<(LogicalQubit, Slot)> {
        assert_eq!((data_n, data_m), (N, M));
        let mut out: Vec<(LogicalQubit, Slot)> = ACTORS
            .iter()
            .map(|&(_, q, (r, c))| (LogicalQubit::new(q), Slot::new(r, c)))
            .collect();
        let taken: Vec<(i32, i32)> = ACTORS.iter().map(|&(_, _, rc)| rc).chain([FREE]).collect();
        let mut next = ACTORS.len() as u32;
        for r in 0..data_n as i32 {
            for c in 0..data_m as i32 {
                if taken.contains(&(r, c)) || next >= circuit.num_qubits() {
                    continue;
                }
                out.push((LogicalQubit::new(next), Slot::new(r, c)));
                next += 1;
            }
        }
        out
    }
}

fn tag(op: &PhysicalOp) -> &'static str {
    match op {
        PhysicalOp::Alloc { .. } => "Alloc",
        PhysicalOp::Free { .. } => "Free",
        PhysicalOp::CultivateMagic { .. } => "CultivateMagic",
        PhysicalOp::PrepareY { .. } => "PrepareY",
        PhysicalOp::MeasureY { .. } => "MeasureY",
        PhysicalOp::Move { .. } => "Move",
        PhysicalOp::Rotate { .. } => "Rotate",
        PhysicalOp::Reconfigure { .. } => "Reconfigure",
        PhysicalOp::Cnot { .. } => "Cnot(corridor)",
        PhysicalOp::BellPrep { .. } => "BellPrep",
        PhysicalOp::TeleCnot { .. } => "TeleCnot",
        PhysicalOp::T { .. } => "T-merge",
        PhysicalOp::S { .. } => "S-merge",
        PhysicalOp::H { .. } => "H",
        PhysicalOp::X { .. } => "X",
        PhysicalOp::Z { .. } => "Z",
    }
}

fn main() {
    let nq = N * M - 1; // 23: all slots minus the free cell
    let q = |i: u32| LogicalQubit::new(i);
    let (a, b, c, h) = (q(0), q(1), q(2), q(3));
    // The paper's 4-gate walkthrough; WALKTHROUGH_EXTENDED=1 appends gates
    // that force a second reshape containing a diagonal move (Se).
    let mut gates = vec![
        LogicalOp::t(b),
        LogicalOp::cnot(b, c),
        LogicalOp::cnot(c, h),
        LogicalOp::t(a),
    ];
    if std::env::var("WALKTHROUGH_EXTENDED").is_ok() {
        gates.extend([
            LogicalOp::cnot(a, h),
            LogicalOp::t(q(14)),
            LogicalOp::cnot(q(14), q(21)),
        ]);
    }
    let circuit = Circuit::with_ops(nq, gates).unwrap();

    let ops = compile_rect_with(&circuit, N, M, Box::new(Pinned), 2.0)
        .expect("walkthrough compile failed");
    // Ground truth: every qubit's physical cell, from the Alloc records.
    let names = ["a", "b", "c", "h"];
    let mut grid: std::collections::HashMap<(i32, i32), String> = Default::default();
    let (mut max_x, mut max_y) = (0, 0);
    for op in &ops {
        if let PhysicalOp::Alloc { qubit, patch, .. } = op {
            let label = names
                .get(qubit.id() as usize)
                .map(|s| s.to_string())
                .unwrap_or_else(|| ".".into());
            grid.insert((patch.x, patch.y), label);
            max_x = max_x.max(patch.x);
            max_y = max_y.max(patch.y);
        }
    }
    println!("initial layout (physical frame, y printed top-down):");
    for y in (0..=max_y + 1).rev() {
        let row: Vec<String> = (0..=max_x + 1)
            .map(|x| grid.get(&(x, y)).cloned().unwrap_or_else(|| "_".into()))
            .collect();
        println!("  y={y}  {}", row.join(" "));
    }
    println!();
    let mut clock = Clock::new();
    println!("{:>6} {:>6}  {:<15} cells", "start", "end", "op");
    for op in &ops {
        let end = clock.tick(op);
        let start = end - op.duration();
        if matches!(op, PhysicalOp::Alloc { .. }) {
            continue; // 23 zero-duration allocs; summarized below
        }
        let detail = if let PhysicalOp::Reconfigure { moves } = op {
            moves
                .iter()
                .map(|(p, d)| format!("({},{}){:?}", p.x, p.y, d))
                .collect::<Vec<_>>()
                .join(" ")
        } else {
            op.operands()
                .iter()
                .map(|p| format!("({},{})", p.x, p.y))
                .collect::<Vec<_>>()
                .join(" ")
        };
        println!("{:>6.1} {:>6.1}  {:<15} {}", start, end, tag(op), detail);
    }
    println!(
        "makespan: {:.1} rounds  ({} ops incl. allocs)",
        clock.timespan(),
        ops.len()
    );

    let (ln, lm) = ((M + 1) as usize, (N + 1) as usize); // x-extent, y-extent
    let _ = fabric_qubits; // grid dims are data + corridor row/column
    let svg = render_svg(
        &ops,
        ln,
        lm,
        VizOptions {
            columns: 7,
            step: 0.5,
            ..Default::default()
        },
    )
    .expect("viz render failed");
    std::fs::write("walkthrough-grid.svg", &svg).unwrap();
    eprintln!("wrote walkthrough-grid.svg ({} bytes)", svg.len());
}
