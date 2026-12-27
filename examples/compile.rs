//! Compile a QASM circuit to the \rush{} ISA and emit the program as JSON.
//!
//!     cargo run --release --example compile -- <circuit.qasm> --region NxM \
//!         [--placement locality|density|spreading] [-o program.json]
//!
//! The JSON goes to stdout unless `-o` names a file, so stages pipe:
//!
//!     compile circuit.qasm --region 6x6 | viz > circuit.svg
//!
//! A one-line summary (makespan, op count) goes to stderr. The JSON holds
//! the metadata, the lossless op stream, and the per-op ASAP schedule.

use std::io::Write;

use rushhour::compile::{DensityPlacement, EvenPlacement, InteractionSpread, PlacementPass};
use rushhour::ir::clock::Clock;
use rushhour::ir::dag::Operation;
use rushhour::ir::physical::PhysicalOp;
use rushhour::optimize::compile_rect_with;
use rushhour::qasm::parse_qasm;
use serde::Serialize;

#[derive(Serialize)]
struct Meta<'a> {
    circuit: &'a str,
    data_n: u32,
    data_m: u32,
    placement: &'a str,
    qubits: u32,
    t_gates: usize,
    s_gates: usize,
    cnots: usize,
    hadamards: usize,
    makespan_rounds: f64,
    num_ops: usize,
    reshapes: usize,
    teleported_cnots: usize,
    cultivations: usize,
    compile_s: f64,
}

#[derive(Serialize)]
struct Program<'a> {
    meta: Meta<'a>,
    ops: &'a [PhysicalOp],
    schedule: Vec<Slot>,
}

#[derive(Serialize)]
struct Slot {
    start: f64,
    end: f64,
}

const USAGE: &str = "usage: compile <circuit.qasm> --region NxM \
[--placement locality|density|spreading] [-o program.json]";

fn main() -> Result<(), String> {
    let mut qasm: Option<String> = None;
    let mut region: Option<(u32, u32)> = None;
    let mut placement_tag = "locality".to_string();
    let mut out_path: Option<String> = None;

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--region" | "-r" => {
                let v = it.next().ok_or(USAGE)?;
                let (n, m) = v.split_once(['x', 'X']).ok_or("--region expects NxM")?;
                region = Some((
                    n.parse().map_err(|_| "--region expects NxM")?,
                    m.parse().map_err(|_| "--region expects NxM")?,
                ));
            }
            "--placement" | "-p" => placement_tag = it.next().ok_or(USAGE)?,
            "-o" | "--output" => out_path = Some(it.next().ok_or(USAGE)?),
            "-h" | "--help" => {
                eprintln!("{USAGE}");
                return Ok(());
            }
            _ if qasm.is_none() && !arg.starts_with('-') => qasm = Some(arg),
            other => return Err(format!("unexpected argument: {other}\n{USAGE}")),
        }
    }
    let qasm = qasm.ok_or(USAGE)?;
    let (dn, dm) = region.ok_or("missing --region NxM")?;

    let src = std::fs::read_to_string(&qasm).map_err(|e| format!("{qasm}: {e}"))?;
    let circuit = parse_qasm(&src)
        .map_err(|e| e.to_string())?
        .without_dead_qubits();
    // Paper names first; the sweep-CSV tags (spread/even/density) stay as aliases.
    let placement: Box<dyn PlacementPass> = match placement_tag.as_str() {
        "locality" | "spread" => Box::new(InteractionSpread),
        "spreading" | "even" => Box::new(EvenPlacement),
        "density" => Box::new(DensityPlacement),
        other => return Err(format!("unknown placement: {other}")),
    };
    if dn * dm < circuit.num_qubits() {
        return Err(format!(
            "region {dn}x{dm} holds {} slots but the circuit has {} live qubits",
            dn * dm,
            circuit.num_qubits()
        ));
    }

    use rushhour::ir::logical::LogicalOp;
    let (mut t_gates, mut s_gates, mut cnots, mut hadamards) = (0, 0, 0, 0);
    for op in circuit.ops() {
        match op {
            LogicalOp::T { .. } => t_gates += 1,
            LogicalOp::S { .. } => s_gates += 1,
            LogicalOp::Cnot { .. } => cnots += 1,
            LogicalOp::H { .. } => hadamards += 1,
            _ => {}
        }
    }

    let t0 = std::time::Instant::now();
    let ops = compile_rect_with(&circuit, dn, dm, placement, 2.0)
        .ok_or("compile failed: region too small to route its merges")?;
    let compile_s = t0.elapsed().as_secs_f64();

    let (mut reshapes, mut teleported_cnots, mut cultivations) = (0, 0, 0);
    for op in &ops {
        match op {
            PhysicalOp::Reconfigure { .. } => reshapes += 1,
            PhysicalOp::TeleCnot { .. } => teleported_cnots += 1,
            PhysicalOp::CultivateMagic { .. } => cultivations += 1,
            _ => {}
        }
    }

    let mut clock = Clock::new();
    let schedule: Vec<Slot> = ops
        .iter()
        .map(|op| {
            let end = clock.tick(op);
            Slot {
                start: end - op.duration(),
                end,
            }
        })
        .collect();

    let stem = std::path::Path::new(&qasm)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("circuit");
    let program = Program {
        meta: Meta {
            circuit: stem,
            data_n: dn,
            data_m: dm,
            placement: &placement_tag,
            qubits: circuit.num_qubits(),
            t_gates,
            s_gates,
            cnots,
            hadamards,
            makespan_rounds: clock.timespan(),
            num_ops: ops.len(),
            reshapes,
            teleported_cnots,
            cultivations,
            compile_s,
        },
        ops: &ops,
        schedule,
    };
    let json = serde_json::to_string(&program).map_err(|e| e.to_string())?;
    match out_path {
        Some(p) => std::fs::write(&p, &json).map_err(|e| e.to_string())?,
        None => {
            let mut stdout = std::io::stdout().lock();
            stdout
                .write_all(json.as_bytes())
                .map_err(|e| e.to_string())?;
            stdout.write_all(b"\n").map_err(|e| e.to_string())?;
        }
    }
    eprintln!(
        "{stem}: q={} T={t_gates} S={s_gates} CNOT={cnots} H={hadamards}",
        circuit.num_qubits()
    );
    eprintln!(
        "{dn}x{dm} {placement_tag}: makespan {:.1} rounds, {} ops \
         ({reshapes} reshapes, {teleported_cnots} teleported CNOTs, \
         {cultivations} cultivations), compiled in {compile_s:.2}s",
        clock.timespan(),
        ops.len()
    );
    Ok(())
}
