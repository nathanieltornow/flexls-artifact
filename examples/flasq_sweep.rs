//! Standalone FLASQ space-time **floor** sweep.
//!
//!   cargo run --release --example flasq_sweep -- <manifest.toml> <out.csv>
//!   CIRCUIT_ROOT=../ftbench-ct/cxt cargo run --release --example flasq_sweep -- ...
//!
//! For each circuit in the manifest this sweeps code distance `d` (odd, over the
//! manifest range) and fluid-ancilla count `A`, and records the FLASQ floor's
//! `(physical qubits, t_success)` **Pareto frontier** under each cost-table
//! [`Mode`] — the non-dominated operating points, one row each. Rows are written
//! with the `csv` crate, serde-serializing a flat [`FloorRow`] (the header is
//! derived from the field names — no hand-aligned format string). This is the
//! FLASQ-floor counterpart of rushhour's own `(phys, t_success)` frontier, on
//! the same axes.
//!
//! This is the Rust home of what `plot_flasq.py::flasq_opt_qh` used to recompute
//! in Python. The physical error model (`p_cyc`, `W`, `P_success`, `T_success`)
//! comes from the single source of truth — [`NoiseParams`] +
//! [`success_estimate`] — so the floor here uses the exact same D8/D9 convention
//! as rushhour's own achieved numbers.

use std::path::{Path, PathBuf};

use indicatif::{ParallelProgressIterator, ProgressBar, ProgressStyle};
use rayon::prelude::*;
use serde::Serialize;

use rushhour::bench::load_manifest;
use rushhour::bench::manifest::Manifest;
use rushhour::flasq::{flasq_invariants, flasq_report_from, grid_distance, Mode};
use rushhour::ler::NoiseParams;
use rushhour::qasm::parse_qasm;
use rushhour::util::{fabric_qubits, min_chip};
use rushhour::Circuit;

/// One FLASQ-floor operating point on the `(phys, t_success)` frontier. Flat so
/// `csv` + serde derive the CSV header directly from the field names.
#[derive(Debug, Serialize)]
struct FloorRow {
    circuit: String,
    mode: &'static str,
    /// Routing convention: "adjacent" (dist=1 lower bound) or "grid"
    /// (placement-conditional, corridor length ~sqrt(q) — the fair bound to
    /// compare a real layout against).
    placement: &'static str,
    circuit_qubits: u32,
    magic_count: u64,
    d: u32,
    ancilla: u32,
    n_tot: u32,
    l: f64,
    s: f64,
    s_cliff: f64,
    phys: u64,
    p_success: f64,
    wall_clock_s: f64,
    t_success_s: f64,
    qubit_hours: f64,
}

/// Shared-line physical qubits for `n_patches` laid out near-square at distance
/// `d`: patches share one separator line (pitch `d+1` data sites), so the grid is
/// one `2*x*y - 1` rotated-surface fabric. Mirrors `paper_plotting.phys_qubits_count`.
fn phys_qubits_count(n_patches: u32, d: u32) -> u64 {
    let mut nx = n_patches.isqrt();
    if nx * nx < n_patches {
        nx += 1;
    }
    let nx = nx.max(1);
    let ny = n_patches.div_ceil(nx);
    let (dx, dy) = min_chip(nx, ny, d).expect("near-square patch grid is valid");
    fabric_qubits(dx, dy).expect("non-empty fabric")
}

/// Ancilla counts to try: every integer up to 64 (dense at the low-`A` end,
/// where the frontier's low-footprint knee lives), then a gentle geometric
/// ladder to a generous cap. Dominated large-`A` points are dropped by the
/// Pareto filter, so the cap only bounds work, not the result.
fn ancilla_ladder(q: u32) -> Vec<u32> {
    let cap = 40 * q + 50;
    let mut v = Vec::new();
    let mut a = 1u32;
    while a <= cap {
        v.push(a);
        a = if a < 64 {
            a + 1
        } else {
            (a as f64 * 1.25) as u32 + 1
        };
    }
    v
}

/// Lower-left Pareto frontier of `(phys, t_success_s)`: the non-dominated points
/// where cutting physical qubits forces a higher `t_success` (and vice versa).
/// Returned sorted by ascending physical qubits.
fn pareto_front(mut points: Vec<FloorRow>) -> Vec<FloorRow> {
    points.sort_by(|a, b| {
        a.phys
            .cmp(&b.phys)
            .then(a.t_success_s.partial_cmp(&b.t_success_s).unwrap())
    });
    let mut front = Vec::new();
    let mut best_t = f64::INFINITY;
    for p in points {
        if p.t_success_s < best_t {
            best_t = p.t_success_s;
            front.push(p);
        }
    }
    front
}

/// Sweep `d` × ancilla `A` from precomputed invariants and return the
/// `(phys, t_success)` Pareto frontier, tagged with `mode`/`placement`.
fn frontier_from_inv(
    inv: &rushhour::flasq::FlasqInvariants,
    q: u32,
    name: &str,
    label: &'static str,
    placement: &'static str,
    manifest: &Manifest,
    noise: &NoiseParams,
) -> Vec<FloorRow> {
    let mut pts: Vec<FloorRow> = Vec::new();
    let mut d = manifest.d_min | 1; // first odd distance >= d_min
    while d <= manifest.d_max {
        for a in ancilla_ladder(q) {
            let n_tot = q + a;
            if let Ok(r) = flasq_report_from(inv, n_tot, d, noise) {
                // FLASQ feasibility: expected error count < 1  <=>  P_success > 1/e.
                if r.p_success > std::f64::consts::E.recip() && r.t_success_s.is_finite() {
                    let phys = phys_qubits_count(n_tot, d);
                    pts.push(FloorRow {
                        circuit: name.to_string(),
                        mode: label,
                        placement,
                        circuit_qubits: q,
                        magic_count: r.magic_count,
                        d: r.d,
                        ancilla: a,
                        n_tot: r.n_tot,
                        l: r.l,
                        s: r.s,
                        s_cliff: r.s_cliff,
                        phys,
                        p_success: r.p_success,
                        wall_clock_s: r.wall_clock_s,
                        t_success_s: r.t_success_s,
                        qubit_hours: phys as f64 * r.t_success_s / 3600.0,
                    });
                }
            }
        }
        d += 2;
    }
    pareto_front(pts)
}

/// The `(phys, t_success)` Pareto frontier at `mode` under BOTH routing
/// conventions: `adjacent` (dist=1 lower bound) and `grid` (placement-conditional,
/// corridor length ~sqrt(q) — the fair bound for a real layout). The gate-sum +
/// DAG build happen once per convention; the `(d, A)` sweep is O(1) per point.
fn frontier(
    live: &Circuit,
    name: &str,
    mode: Mode,
    label: &'static str,
    manifest: &Manifest,
    noise: &NoiseParams,
) -> Vec<FloorRow> {
    let q = live.num_qubits();
    if q == 0 {
        return Vec::new();
    }
    let inv_adj = flasq_invariants(live, mode, |_, _| 1);
    let inv_grid = flasq_invariants(live, mode, grid_distance(q));
    let mut out = frontier_from_inv(&inv_adj, q, name, label, "adjacent", manifest, noise);
    out.extend(frontier_from_inv(
        &inv_grid, q, name, label, "grid", manifest, noise,
    ));
    out
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: flasq_sweep <manifest.toml> <out.csv>".into());
    }
    let manifest = load_manifest(Path::new(&args[0])).map_err(|e| e.to_string())?;
    let noise = manifest.noise.into_params();
    let root = PathBuf::from(
        std::env::var("CIRCUIT_ROOT").unwrap_or_else(|_| manifest.circuit_root.clone()),
    );
    eprintln!(
        "flasq floor: {} circuits | d {}..={}",
        manifest.circuits.len(),
        manifest.d_min,
        manifest.d_max,
    );

    // Parse serially (fast I/O), then build every circuit's frontiers in parallel.
    let circuits: Vec<(String, Circuit)> = manifest
        .circuits
        .iter()
        .map(|cspec| {
            let path = root.join(&cspec.path);
            let src =
                std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let circuit = parse_qasm(&src).map_err(|e| format!("{}: {e}", path.display()))?;
            Ok((cspec.name.clone(), circuit))
        })
        .collect::<Result<_, String>>()?;

    let bar = progress_bar(circuits.len() as u64);
    let rows: Vec<FloorRow> = circuits
        .par_iter()
        .progress_with(bar.clone())
        .flat_map(|(name, circuit)| {
            let live = circuit.without_dead_qubits();
            [
                (Mode::Conservative, "conservative"),
                (Mode::Optimistic, "optimistic"),
            ]
            .into_iter()
            .flat_map(|(mode, label)| frontier(&live, name, mode, label, &manifest, &noise))
            .collect::<Vec<_>>()
        })
        .collect();
    bar.finish_and_clear();

    let mut wtr = csv::Writer::from_path(&args[1]).map_err(|e| e.to_string())?;
    for row in &rows {
        wtr.serialize(row).map_err(|e| e.to_string())?;
    }
    wtr.flush().map_err(|e| e.to_string())?;
    eprintln!("wrote {} ({} rows)", args[1], rows.len());
    Ok(())
}

/// A circuit-granularity progress bar: spinner, elapsed/ETA, bar, and the current
/// circuit name.
fn progress_bar(n: u64) -> ProgressBar {
    let bar = ProgressBar::new(n);
    bar.set_style(
        ProgressStyle::with_template(
            "{spinner:.green} [{elapsed_precise}] [{wide_bar:.cyan/blue}] {pos}/{len} (eta {eta}) {msg}",
        )
        .unwrap()
        .progress_chars("=>-"),
    );
    bar
}
