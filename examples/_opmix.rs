//! Physical-op mix of one compiled circuit: counts and duration-weighted share.
use rushhour::compile::driver::compile;
use rushhour::ir::dag::Operation;
use rushhour::ir::physical::PhysicalOp;
use rushhour::qasm::parse_qasm;

fn kind(op: &PhysicalOp) -> &'static str {
    match op {
        PhysicalOp::Alloc { .. } => "alloc",
        PhysicalOp::Free { .. } => "free",
        PhysicalOp::H { .. } => "h",
        PhysicalOp::X { .. } => "x",
        PhysicalOp::Z { .. } => "z",
        PhysicalOp::PrepareY { .. } => "prep_y",
        PhysicalOp::MeasureY { .. } => "meas_y",
        PhysicalOp::Move { .. } => "move",
        PhysicalOp::Reconfigure { .. } => "reconfigure",
        PhysicalOp::T { .. } => "t_merge",
        PhysicalOp::S { .. } => "s_merge",
        PhysicalOp::TeleCnot { .. } => "telecnot",
        PhysicalOp::BellPrep { .. } => "bellprep",
        PhysicalOp::Cnot { .. } => "cnot",
        PhysicalOp::CultivateMagic { .. } => "cultivate",
        PhysicalOp::Rotate { .. } => "rotate",
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let src = std::fs::read_to_string(&args[0]).expect("qasm path");
    let (n, m): (u32, u32) = (args[1].parse().unwrap(), args[2].parse().unwrap());
    let circuit = parse_qasm(&src).expect("parse");
    let ops = compile(&circuit, n, m).expect("compile");
    let mut count = std::collections::BTreeMap::new();
    let mut dur = std::collections::BTreeMap::new();
    for op in &ops {
        *count.entry(kind(op)).or_insert(0u32) += 1;
        *dur.entry(kind(op)).or_insert(0.0f64) += op.duration();
    }
    let total: f64 = dur.values().sum();
    println!("{} ops, total serial duration {total:.1}", ops.len());
    for (k, c) in &count {
        println!(
            "  {k:12} n={c:>5}  dur={:>8.1}  ({:>4.1}%)",
            dur[k],
            100.0 * dur[k] / total
        );
    }
}
