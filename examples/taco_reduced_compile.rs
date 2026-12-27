//! Compile one TACO-reduced circuit end to end and print its makespan.
//!
//!   cargo run --release --example taco_reduced_compile -- <circuit.qasm>
//!
//! Parses a reduced-circuit QASM (as emitted by the TACO Clifford reduction),
//! compiles it onto a generous square data rectangle, and scores it at the
//! chip's code distance ladder, reporting the reaction-aware makespan at d=9.

use std::path::Path;

use rushhour::bench::sweep::score_program;
use rushhour::compile::EvenPlacement;
use rushhour::ler::NoiseParams;
use rushhour::optimize::compile_rect_with;
use rushhour::qasm::parse_qasm_file;
use rushhour::Rigor;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args
        .first()
        .ok_or("usage: taco_reduced_compile <circuit.qasm>")?;
    let circuit = parse_qasm_file(Path::new(path)).map_err(|e| e.to_string())?;
    let n = circuit.num_qubits();

    // A square rectangle with slack on every side: room for the parallel merges
    // to route without cramping.
    let side = n + 4;
    let ops = compile_rect_with(&circuit, side, side, Box::new(EvenPlacement), 2.0)
        .ok_or("circuit did not fit the rectangle")?;

    let noise = NoiseParams::default();
    let rows = score_program(
        path,
        "taco_reduced",
        &circuit,
        &ops,
        3,
        21,
        &noise,
        Rigor::Boundary,
    )
    .map_err(|e| e.to_string())?;

    println!("circuit: {path}  ({n} qubits)");
    println!("rectangle: {side} x {side} data patches");
    for r in &rows {
        if r.d == 9 {
            println!(
                "d=9: makespan = {} logical timesteps (magic={})",
                r.timesteps, r.magic_count
            );
        }
    }
    Ok(())
}
