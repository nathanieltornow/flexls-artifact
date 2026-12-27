//! Score a directory of rushhour-format artifacts across code distance → CSV.
//!
//!   cargo run --release --example eval_artifacts -- <manifest.toml> <out.csv> <dir>
//!
//! `<dir>` holds rushhour/v2 `ProgramArtifact` JSONs as written by the
//! DASCOT/SCMR baseline runners (`benchmarks/run/`). Each is scored across the
//! manifest's `d` range through the *same* [`score_program`] scorer the rushhour
//! rectangle sweep uses, so this CSV is column-identical to `rushhour_sweep`'s and
//! the two join directly on `circuit`/`d`. Only the manifest's `d_min`/`d_max` and
//! `[noise]` are read; artifacts carry their own logical circuit and fixed layout,
//! so no `[[chip]]`, no circuit list, and no `$CIRCUIT_ROOT` are needed.
//!
//! Filenames drive identity: `<circuit>.s<seed>.json` → `selector = s<seed>`
//! (DASCOT per-seed trials); `<circuit>.json` → `selector = -` (deterministic
//! SCMR).

use std::path::{Path, PathBuf};

use rayon::prelude::*;

use rushhour::artifact::{load_program, ProgramArtifact};
use rushhour::bench::load_manifest;
use rushhour::bench::sweep::{score_program, SweepRow};
use rushhour::ir::physical::PhysicalOp;

/// `(circuit, selector)` from an artifact filename stem: `<c>.s<seed>` → (c,
/// `s<seed>`) for a seeded trial, else (stem, `-`).
fn identity_from_stem(stem: &str) -> (String, String) {
    if let Some((head, seed)) = stem.rsplit_once(".s") {
        if !seed.is_empty() && seed.bytes().all(|b| b.is_ascii_digit()) {
            return (head.to_string(), format!("s{seed}"));
        }
    }
    (stem.to_string(), "-".to_string())
}

/// Insert a Y-basis measurement after each `T` (on its magic patch) when the
/// program has none — matches rushhour's post-T Clifford-correction model so the
/// same scorer (including certification) applies. Idempotent: a no-op for
/// artifacts already built with `MeasureY` (the current DASCOT/SCMR runners), and
/// a compatibility shim for any pre-model artifacts still on disk.
fn normalize_external_ops(ops: &[PhysicalOp]) -> Vec<PhysicalOp> {
    if ops.iter().any(|o| matches!(o, PhysicalOp::MeasureY { .. })) {
        return ops.to_vec();
    }
    let mut out = Vec::with_capacity(ops.len() + ops.len() / 4);
    for op in ops {
        out.push(op.clone());
        if let PhysicalOp::T { magic, .. } = op {
            out.push(PhysicalOp::MeasureY { patch: *magic });
        }
    }
    out
}

/// Every `*.json` artifact in `dir` as `(circuit, selector, artifact)`, ops
/// normalized to the post-T model. An unreadable file is warned and skipped.
fn load_dir(dir: &Path) -> Vec<(String, String, ProgramArtifact)> {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("cannot read {}: {err}", dir.display());
            return Vec::new();
        }
    };
    let mut out = Vec::new();
    for e in entries.flatten() {
        let path = e.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let (circuit, selector) = identity_from_stem(stem);
        match load_program(&path) {
            Ok(mut art) => {
                art.ops = normalize_external_ops(&art.ops);
                out.push((circuit, selector, art));
            }
            Err(err) => eprintln!("warning: skip {}: {err}", path.display()),
        }
    }
    out
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: eval_artifacts <manifest.toml> <out.csv> <dir>".into());
    }
    let manifest = load_manifest(Path::new(&args[0])).map_err(|e| e.to_string())?;
    let out = &args[1];
    let dir = PathBuf::from(&args[2]);
    let noise = manifest.noise.into_params();

    let arts = load_dir(&dir);
    eprintln!(
        "eval_artifacts: {} artifact(s) from {} | d {}..={}",
        arts.len(),
        dir.display(),
        manifest.d_min,
        manifest.d_max,
    );
    if arts.is_empty() {
        return Err("no artifacts found".into());
    }

    // Score each artifact across d in parallel; a certify/replay failure warns and
    // contributes no rows.
    let rows: Vec<SweepRow> = arts
        .par_iter()
        .flat_map_iter(|(circuit, selector, art)| {
            match score_program(
                circuit,
                selector,
                &art.circuit,
                &art.ops,
                manifest.d_min,
                manifest.d_max,
                &noise,
                rushhour::Rigor::Structural,
            ) {
                Ok(rows) => rows,
                Err(err) => {
                    eprintln!("warning: {circuit} [{selector}]: {err}");
                    Vec::new()
                }
            }
        })
        .collect();

    let mut wtr = csv::Writer::from_path(out).map_err(|e| e.to_string())?;
    for row in &rows {
        wtr.serialize(row).map_err(|e| e.to_string())?;
    }
    wtr.flush().map_err(|e| e.to_string())?;
    eprintln!("wrote {out} ({} rows)", rows.len());
    Ok(())
}
