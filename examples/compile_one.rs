//! Compile ONE QASM circuit to the \rush{} ISA and render its execution.
//!
//!     cargo run --release --example compile_one -- <circuit.qasm> <data_n> <data_m> [spread|even|density] [max_rounds]
//!
//! Prints the emitted physical-op stream with each op's ASAP start/end in
//! logical rounds (the replay Clock), then writes `<circuit>-grid.svg` with
//! one lattice panel per half-round, up to `max_rounds` (default 20) --- a
//! full benchmark yields thousands of panels otherwise. Placement defaults
//! to `spread` (InteractionSpread); the region must hold the circuit's
//! live qubits.

use rushhour::compile::{DensityPlacement, EvenPlacement, InteractionSpread, PlacementPass};
use rushhour::ir::clock::Clock;
use rushhour::ir::dag::Operation;
use rushhour::ir::physical::PhysicalOp;
use rushhour::optimize::compile_rect_with;
use rushhour::qasm::parse_qasm;
use rushhour::viz::{render_svg, VizOptions};

fn tag(op: &PhysicalOp) -> String {
    let s = format!("{op:?}");
    s.split(&['{', '('][..])
        .next()
        .unwrap_or(&s)
        .trim()
        .to_string()
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 || args.len() > 5 {
        return Err(
            "usage: compile_one <circuit.qasm> <data_n> <data_m> [spread|even|density] [max_rounds]"
                .into(),
        );
    }
    let src = std::fs::read_to_string(&args[0]).map_err(|e| format!("{}: {e}", args[0]))?;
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
    let placement: Box<dyn PlacementPass> = match args.get(3).map(String::as_str) {
        None | Some("spread") => Box::new(InteractionSpread),
        Some("even") => Box::new(EvenPlacement),
        Some("density") => Box::new(DensityPlacement),
        Some(other) => return Err(format!("unknown placement: {other}")),
    };
    if dn * dm < circuit.num_qubits() {
        return Err(format!(
            "region {dn}x{dm} holds {} slots but the circuit has {} live qubits",
            dn * dm,
            circuit.num_qubits()
        ));
    }

    let ops = compile_rect_with(&circuit, dn, dm, placement, 2.0)
        .ok_or("compile failed: region too small to route its merges")?;

    let mut clock = Clock::new();
    println!("{:>7} {:>7}  {:<16} cells", "start", "end", "op");
    for op in &ops {
        let end = clock.tick(op);
        let start = end - op.duration();
        if matches!(op, PhysicalOp::Alloc { .. }) {
            continue;
        }
        let detail = match op {
            PhysicalOp::Reconfigure { moves } => moves
                .iter()
                .map(|(p, d)| format!("({},{}){:?}", p.x, p.y, d))
                .collect::<Vec<_>>()
                .join(" "),
            _ => op
                .operands()
                .iter()
                .map(|p| format!("({},{})", p.x, p.y))
                .collect::<Vec<_>>()
                .join(" "),
        };
        println!("{:>7.1} {:>7.1}  {:<16} {}", start, end, tag(op), detail);
    }
    println!(
        "makespan: {:.1} rounds  ({} ops incl. allocs)",
        clock.timespan(),
        ops.len()
    );

    let stem = std::path::Path::new(&args[0])
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("circuit");
    let out = format!("{stem}-grid.svg");
    let max_rounds: u32 = args
        .get(4)
        .map(|s| {
            s.parse()
                .map_err(|e: std::num::ParseIntError| e.to_string())
        })
        .transpose()?
        .unwrap_or(20);
    let svg = render_svg(
        &ops,
        (dm + 1) as usize,
        (dn + 1) as usize,
        VizOptions {
            step: 0.5,
            t_stop: Some(max_rounds),
            ..Default::default()
        },
    )?;
    std::fs::write(&out, &svg).map_err(|e| e.to_string())?;
    eprintln!("wrote {out} ({} bytes)", svg.len());
    Ok(())
}
