//! Dump the slot assignment of each sweep placement strategy for one circuit
//! and one `data_n x data_m` region, as CSV on stdout:
//!
//!     strategy,data_n,data_m,qubit,row,col,load
//!
//! `load` is the qubit's merge-bearing gate count (CNOTs + T/S), the quantity
//! DensityPlacement orders by, so a plot can color patches by it.
//!
//!     cargo run --release --example dump_placements -- <circuit.qasm> <data_n> <data_m>

use rushhour::compile::{DensityPlacement, EvenPlacement, InteractionSpread, PlacementPass};
use rushhour::ir::logical::LogicalOp;
use rushhour::qasm::parse_qasm;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: dump_placements <circuit.qasm> <data_n> <data_m>".into());
    }
    let src = std::fs::read_to_string(&args[0]).map_err(|e| e.to_string())?;
    let circuit = parse_qasm(&src)
        .map_err(|e| e.to_string())?
        .without_dead_qubits();
    let (dn, dm): (u32, u32) = (
        args[1]
            .parse()
            .map_err(|e: std::num::ParseIntError| e.to_string())?,
        args[2]
            .parse()
            .map_err(|e: std::num::ParseIntError| e.to_string())?,
    );

    let mut load = vec![0u64; circuit.num_qubits() as usize];
    for op in circuit.ops() {
        match op {
            LogicalOp::Cnot { control, target } => {
                load[control.0 as usize] += 1;
                load[target.0 as usize] += 1;
            }
            LogicalOp::T { qubit, .. } | LogicalOp::S { qubit, .. } => {
                load[qubit.0 as usize] += 1;
            }
            _ => {}
        }
    }

    let strategies: Vec<(&str, Box<dyn PlacementPass>)> = vec![
        ("spread", Box::new(InteractionSpread)),
        ("even", Box::new(EvenPlacement)),
        ("density", Box::new(DensityPlacement)),
    ];
    println!("strategy,data_n,data_m,qubit,row,col,load");
    for (name, pass) in strategies {
        for (q, slot) in pass.place(&circuit, dn, dm) {
            println!(
                "{name},{dn},{dm},{},{},{},{}",
                q.0, slot.row, slot.col, load[q.0 as usize]
            );
        }
    }
    Ok(())
}
