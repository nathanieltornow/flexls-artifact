//! Standalone rushhour **compilation** sweep → CSV.
//!
//!     cargo run --release --example rushhour_sweep -- <manifest.toml> <out.csv>
//!     CIRCUIT_ROOT=../ftbench-ct/cxt cargo run --release --example rushhour_sweep -- ...
//!
//! The achieved-side twin of `flasq_sweep`: for each circuit it sweeps the data
//! rectangle `data_n × data_m` and code distance `d`, writing one row per
//! `(rectangle, d)` operating point through the `csv` crate (serde). Operating
//! points are chip-independent (metrics depend only on the rectangle and `d`), so
//! this is fully chip-free — the rectangle range is bounded by the circuit
//! (`circuit_rectangles`), and the manifest needs no `[[chip]]` entries.
//!
//! Efficiency mirrors `flasq_sweep`'s invariants split. Each rectangle is:
//!   1. compiled ONCE (`compile_rect` is distance-free), and
//!   2. its distance-INDEPENDENT score prepared ONCE (`prepare_score`: replay the
//!      ops, recover exposure / bbox / op counts / schedule),
//!      then `finish(d, noise)` prices it at every `d` whose grid admits it. So the
//!      `O(gates)` compile + replay happen once per rectangle, not once per `(rect, d)`.

use std::path::{Path, PathBuf};

use indicatif::{ParallelProgressIterator, ProgressBar, ProgressStyle};
use rayon::prelude::*;

use rushhour::bench::load_manifest;
use rushhour::bench::sweep::{score_program, SweepRow};
use rushhour::compile::InteractionSpread;
use rushhour::ler::peak_merge_concurrency;
use rushhour::optimize::{circuit_rectangles, compile_rect_with, demand_area_cap, max_area_cap};
use rushhour::qasm::parse_qasm;
use rushhour::Circuit;

type PlacementCtor = fn() -> Box<dyn rushhour::compile::PlacementPass>;

/// Score ONE `data_n × data_m` rectangle: compile it once per cultivation
/// occupancy class ([`rushhour::ler::NoiseParams::occupancy_classes`] — the
/// `CultivateMagic` scheduling occupancy is distance-dependent), then hand
/// each class's ops to the shared [`score_program`] scorer for that class's
/// distances. This is one work unit of the flat, LPT-scheduled parallel sweep.
fn score_rectangle(
    circuit: &Circuit,
    name: &str,
    dn: u32,
    dm: u32,
    d_min: u32,
    d_max: u32,
    noise: &rushhour::ler::NoiseParams,
) -> Vec<SweepRow> {
    // No single placer owns the frontier: spread, even, and density each win
    // rectangles the others lose, so the sweep compiles all three per
    // rectangle and lets the Pareto filter keep whichever dominates where.
    let placements: Vec<(&str, PlacementCtor)> = vec![
        ("spread", || Box::new(InteractionSpread)),
        ("even", || Box::new(rushhour::compile::EvenPlacement)),
        ("density", || Box::new(rushhour::compile::DensityPlacement)),
    ];
    // The placer x occupancy-class product is embarrassingly parallel; running
    // it flat keeps the sweep's tail from serializing on one heavy rectangle.
    let classes = noise.occupancy_classes(d_min, d_max);
    let units: Vec<(&str, PlacementCtor, f64, Vec<u32>)> = placements
        .into_iter()
        .flat_map(|(tag, ctor)| {
            classes
                .iter()
                .map(move |(rounds, ds)| (tag, ctor, *rounds, ds.clone()))
        })
        .collect();
    units
        .into_par_iter()
        .flat_map(|(tag, ctor, cult_rounds, ds)| {
            let selector = format!("{dn}x{dm}:{tag}");
            let t0 = std::time::Instant::now();
            let Some(ops) = compile_rect_with(circuit, dn, dm, ctor(), cult_rounds) else {
                return Vec::new();
            };
            // A compile that can't be certified/replayed is dropped from the frontier.
            let mut scored = score_program(
                name,
                &selector,
                circuit,
                &ops,
                ds[0],
                *ds.last().expect("non-empty occupancy class"),
                noise,
                rushhour::Rigor::Boundary,
            )
            .unwrap_or_default();
            // Compile + certify + score, timed once per program; every d row of
            // the same program shares the value.
            let secs = t0.elapsed().as_secs_f64();
            for r in &mut scored {
                r.compile_s = secs;
            }
            scored
        })
        .collect()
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

/// Score a flat pool of `(circuit, rectangle)` work units in parallel,
/// longest-first (LPT) so the expensive compiles start early and the cheap ones
/// backfill the tail. Sorts `work` in place.
fn score_work(
    work: &mut [(usize, u32, u32)],
    props: &[(u32, u32)],
    circuits: &[(String, Circuit)],
    d_min: u32,
    d_max: u32,
    noise: &rushhour::ler::NoiseParams,
    label: &str,
) -> Vec<SweepRow> {
    work.sort_by(|&(a, an, am), &(b, bn, bm)| (props[b].0, bn * bm).cmp(&(props[a].0, an * am)));
    let bar = progress_bar(work.len() as u64);
    bar.set_message(label.to_string());
    let rows = work
        .par_iter()
        .progress_with(bar.clone())
        .flat_map(|&(ci, dn, dm)| {
            let (name, circuit) = &circuits[ci];
            score_rectangle(circuit, name, dn, dm, d_min, d_max, noise)
        })
        .collect();
    bar.finish_and_clear();
    rows
}

/// True iff the `(phys, t_success)` frontier is still meaningfully improving at
/// its most-spread point — the last-segment relative slope exceeds a threshold —
/// so more spread would help and the circuit was cut short by its initial cap.
fn tail_is_steep(mut pts: Vec<(u64, f64)>) -> bool {
    const THRESH: f64 = 0.15;
    pts.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.partial_cmp(&b.1).unwrap()));
    let mut front: Vec<(u64, f64)> = Vec::new();
    let mut best = f64::INFINITY;
    for (p, t) in pts {
        if t < best {
            best = t;
            front.push((p, t));
        }
    }
    if front.len() < 3 {
        return false;
    }
    // Measure across a real footprint span, not just the final pair: with
    // several placements per rectangle, adjacent front points can sit at
    // near-identical phys, making the last segment arbitrarily short and its
    // slope pure noise.
    let (p1, t1) = front[front.len() - 1];
    let (p0, t0) = front[..front.len() - 1]
        .iter()
        .rev()
        .find(|&&(p, _)| (p as f64) * 1.5 <= p1 as f64)
        .copied()
        .unwrap_or(front[front.len() - 2]);
    if t0 <= 0.0 || p1 <= p0 {
        return false;
    }
    (t0 - t1) / t0 / ((p1 - p0) as f64 / p0 as f64) > THRESH
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: rushhour_sweep <manifest.toml> <out.csv>".into());
    }
    let manifest = load_manifest(Path::new(&args[0])).map_err(|e| e.to_string())?;
    let noise = manifest.noise.into_params();
    let root = PathBuf::from(
        std::env::var("CIRCUIT_ROOT").unwrap_or_else(|_| manifest.circuit_root.clone()),
    );
    eprintln!(
        "rushhour sweep: {} circuits | d {}..={}",
        manifest.circuits.len(),
        manifest.d_min,
        manifest.d_max,
    );

    // Parse serially (fast I/O).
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

    // Per-circuit props: qubit count Q (LPT cost proxy) and peak merge concurrency
    // (routing demand, which caps the useful rectangle spread).
    let props: Vec<(u32, u32)> = circuits
        .iter()
        .map(|(_, c)| {
            let live = c.without_dead_qubits();
            (live.num_qubits(), peak_merge_concurrency(&live.to_dag()))
        })
        .collect();

    // Round 1: each circuit's rectangles up to its routing-demand cap.
    let caps: Vec<u32> = props
        .iter()
        .map(|&(q, pm)| demand_area_cap(q, pm))
        .collect();
    let mut work: Vec<(usize, u32, u32)> = props
        .iter()
        .enumerate()
        .flat_map(|(ci, &(q, _))| {
            circuit_rectangles(q, caps[ci])
                .into_iter()
                .map(move |(dn, dm)| (ci, dn, dm))
        })
        .collect();
    let mut rows = score_work(
        &mut work,
        &props,
        &circuits,
        manifest.d_min,
        manifest.d_max,
        &noise,
        "round 1",
    );

    // Round 2 (adaptive): extend spread ONLY for circuits whose frontier is still
    // improving at the cap — compile the new (larger) rectangles up to max_area_cap.
    let name_to_ci: std::collections::HashMap<&str, usize> = circuits
        .iter()
        .enumerate()
        .map(|(ci, (n, _))| (n.as_str(), ci))
        .collect();
    let mut by_circuit: Vec<Vec<(u64, f64)>> = vec![Vec::new(); circuits.len()];
    for r in &rows {
        by_circuit[name_to_ci[r.circuit.as_str()]].push((r.phys, r.t_success_s));
    }
    let steep: Vec<usize> = (0..circuits.len())
        .filter(|&ci| tail_is_steep(by_circuit[ci].clone()))
        .collect();
    if !steep.is_empty() {
        eprintln!(
            "adaptive: {} circuit(s) still improving at cap, extending spread: {}",
            steep.len(),
            steep
                .iter()
                .map(|&ci| circuits[ci].0.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
        let mut work2: Vec<(usize, u32, u32)> = Vec::new();
        for &ci in &steep {
            let (q, _) = props[ci];
            for (dn, dm) in circuit_rectangles(q, max_area_cap(q)) {
                if dn * dm > caps[ci] {
                    work2.push((ci, dn, dm)); // only the NEW, larger rectangles
                }
            }
        }
        let rows2 = score_work(
            &mut work2,
            &props,
            &circuits,
            manifest.d_min,
            manifest.d_max,
            &noise,
            "round 2 (extend)",
        );
        rows.extend(rows2);
    }

    let mut wtr = csv::Writer::from_path(&args[1]).map_err(|e| e.to_string())?;
    for row in &rows {
        wtr.serialize(row).map_err(|e| e.to_string())?;
    }
    wtr.flush().map_err(|e| e.to_string())?;
    eprintln!("wrote {} ({} rows)", args[1], rows.len());
    Ok(())
}
