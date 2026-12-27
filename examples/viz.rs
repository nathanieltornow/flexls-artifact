//! Render a compiled \rush{} program (JSON from `compile`) as an SVG.
//!
//!     cargo run --release --example viz -- [program.json] [--max-rounds N] [-o out.svg]
//!
//! Reads the JSON program from the positional file, or from stdin when no
//! file is given, so stages pipe:
//!
//!     compile circuit.qasm --region 6x6 | viz > circuit.svg
//!
//! The SVG goes to stdout unless `-o` names a file: one lattice panel per
//! half-round, up to `--max-rounds` (default 20) --- a full benchmark
//! yields thousands of panels otherwise.

use std::io::{Read, Write};

use rushhour::ir::physical::PhysicalOp;
use rushhour::viz::{render_svg, VizOptions};
use serde::Deserialize;

#[derive(Deserialize)]
struct Meta {
    data_n: u32,
    data_m: u32,
}

#[derive(Deserialize)]
struct Program {
    meta: Meta,
    ops: Vec<PhysicalOp>,
}

const USAGE: &str = "usage: viz [program.json] [--max-rounds N] [-o out.svg]";

fn main() -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut max_rounds: u32 = 20;
    let mut out_path: Option<String> = None;

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--max-rounds" | "-m" => {
                max_rounds = it
                    .next()
                    .ok_or(USAGE)?
                    .parse()
                    .map_err(|_| "--max-rounds expects a number")?;
            }
            "-o" | "--output" => out_path = Some(it.next().ok_or(USAGE)?),
            "-h" | "--help" => {
                eprintln!("{USAGE}");
                return Ok(());
            }
            _ if input.is_none() && !arg.starts_with('-') => input = Some(arg),
            other => return Err(format!("unexpected argument: {other}\n{USAGE}")),
        }
    }

    let src = match &input {
        Some(path) => std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?,
        None => {
            let mut buf = String::new();
            std::io::stdin()
                .read_to_string(&mut buf)
                .map_err(|e| e.to_string())?;
            buf
        }
    };
    let program: Program = serde_json::from_str(&src).map_err(|e| e.to_string())?;

    let svg = render_svg(
        &program.ops,
        (program.meta.data_m + 1) as usize,
        (program.meta.data_n + 1) as usize,
        VizOptions {
            step: 0.5,
            t_stop: Some(max_rounds),
            ..Default::default()
        },
    )?;
    match out_path {
        Some(p) => {
            std::fs::write(&p, &svg).map_err(|e| e.to_string())?;
            eprintln!("wrote {p} ({} bytes)", svg.len());
        }
        None => {
            std::io::stdout()
                .lock()
                .write_all(svg.as_bytes())
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}
