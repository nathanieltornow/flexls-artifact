//! Litinski space-time footprint for the three surgery architectures → CSV.
//!
//!   cargo run --release --example litinski_sweep -- <manifest.toml> <out.csv>
//!   CIRCUIT_ROOT=../ftbench-ct/cxt cargo run --release --example litinski_sweep -- ...
//!
//! Reuses the same TOML manifest as `rushhour_sweep` for the circuit list (the
//! `[noise]`/`d`/`[[chip]]` fields are ignored). For each circuit it emits one
//! row per architecture. The footprint depends only on the circuit: the number
//! of logical qubits `n` (after dropping dead qubits) and the T-count `N_T`
//! (both `t` and `tdg` consume a magic state).
//!
//! Architecture cost model (Litinski, "A Game of Surface Codes", arXiv:1808.02892,
//! Table in §V — units of logical tiles and logical time steps):
//!
//!   | Architecture | time steps | tiles            |
//!   | ------------ | ---------- | ---------------- |
//!   | Compact      | 9·N_T      | 1.5·n + 3        |
//!   | Intermediate | 5·N_T      | 2·n + 4          |
//!   | Fast         | 1·N_T      | 2·n + √(8·n) + 1 |
//!
//! `volume = tiles · time_steps` (logical space-time volume, tile·steps). Tiles
//! are reported as the exact real-valued formula, not rounded to a patch count.

use std::path::{Path, PathBuf};

use serde::Serialize;

use rushhour::bench::load_manifest;
use rushhour::qasm::parse_qasm;
use rushhour::{Circuit, LogicalOp};

/// One `(circuit, architecture)` operating point.
#[derive(Serialize)]
struct Row {
    circuit: String,
    /// Logical qubit count `n` (dead qubits dropped).
    n: u32,
    /// T-count `N_T` (`t` and `tdg` both counted).
    n_t: u64,
    architecture: &'static str,
    time_steps: u64,
    tiles: f64,
    volume: f64,
}

/// Number of T gates in the circuit: every `T`/`T†` teleportation consumes one
/// magic state, so both adjoint polarities count toward `N_T`.
fn t_count(circuit: &Circuit) -> u64 {
    circuit
        .ops()
        .iter()
        .filter(|op| matches!(op, LogicalOp::T { .. }))
        .count() as u64
}

/// The three architectures' rows for one circuit given its `(n, N_T)`.
fn rows_for(name: &str, n: u32, n_t: u64) -> [Row; 3] {
    let nf = n as f64;
    let mk = |architecture, time_steps: u64, tiles: f64| Row {
        circuit: name.to_string(),
        n,
        n_t,
        architecture,
        time_steps,
        tiles,
        volume: tiles * time_steps as f64,
    };
    [
        mk("compact", 9 * n_t, 1.5 * nf + 3.0),
        mk("intermediate", 5 * n_t, 2.0 * nf + 4.0),
        mk("fast", n_t, 2.0 * nf + (8.0 * nf).sqrt() + 1.0),
    ]
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: litinski_sweep <manifest.toml> <out.csv>".into());
    }
    let manifest = load_manifest(Path::new(&args[0])).map_err(|e| e.to_string())?;
    let root = PathBuf::from(
        std::env::var("CIRCUIT_ROOT").unwrap_or_else(|_| manifest.circuit_root.clone()),
    );
    eprintln!("litinski sweep: {} circuits", manifest.circuits.len());

    let mut wtr = csv::Writer::from_path(&args[1]).map_err(|e| e.to_string())?;
    let mut n_rows = 0usize;
    for cspec in &manifest.circuits {
        let path = root.join(&cspec.path);
        let src = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let circuit = parse_qasm(&src).map_err(|e| format!("{}: {e}", path.display()))?;
        let live = circuit.without_dead_qubits();
        for row in rows_for(&cspec.name, live.num_qubits(), t_count(&live)) {
            wtr.serialize(row).map_err(|e| e.to_string())?;
            n_rows += 1;
        }
    }
    wtr.flush().map_err(|e| e.to_string())?;
    eprintln!("wrote {} ({} rows)", args[1], n_rows);
    Ok(())
}
