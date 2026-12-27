//! Dump the distance-independent FLASQ invariants per circuit to CSV.
//!
//!   cargo run --release --example flasq_invariants -- <manifest.toml> <out.csv>
//!   CIRCUIT_ROOT=../ftbench-ct/cxt cargo run --release --example flasq_invariants -- ...
//!
//! One row per circuit: qubit count, T-count, measurement depth, merge floor,
//! and the Clifford volume under the optimistic and conservative cost columns
//! (adjacent-distance lower bound). These are the O(gates) quantities the
//! space-time floor is re-priced from at every code distance.

use std::path::{Path, PathBuf};

use rushhour::bench::load_manifest;
use rushhour::flasq::{flasq_invariants, Mode};
use rushhour::qasm::parse_qasm;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: flasq_invariants <manifest.toml> <out.csv>".into());
    }
    let manifest = load_manifest(Path::new(&args[0])).map_err(|e| e.to_string())?;
    let root = PathBuf::from(
        std::env::var("CIRCUIT_ROOT").unwrap_or_else(|_| manifest.circuit_root.clone()),
    );
    let mut wtr = csv::Writer::from_path(&args[1]).map_err(|e| e.to_string())?;
    wtr.write_record([
        "circuit",
        "q",
        "m",
        "d_meas",
        "l_merge",
        "v_cliff_opt",
        "v_cliff_cons",
    ])
    .map_err(|e| e.to_string())?;
    for cspec in &manifest.circuits {
        let path = root.join(&cspec.path);
        let src = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let circuit = parse_qasm(&src).map_err(|e| format!("{}: {e}", path.display()))?;
        let live = circuit.without_dead_qubits();
        let opt = flasq_invariants(&live, Mode::Optimistic, |_, _| 1);
        let cons = flasq_invariants(&live, Mode::Conservative, |_, _| 1);
        wtr.write_record([
            cspec.name.clone(),
            opt.q.to_string(),
            opt.m.to_string(),
            opt.d_meas.to_string(),
            opt.l_merge.to_string(),
            opt.v_cliff.to_string(),
            cons.v_cliff.to_string(),
        ])
        .map_err(|e| e.to_string())?;
    }
    wtr.flush().map_err(|e| e.to_string())?;
    eprintln!("wrote {} ({} circuits)", args[1], manifest.circuits.len());
    Ok(())
}
