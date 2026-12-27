//! Benchmark manifest loading.
//!
//! A TOML manifest describes a suite of circuits × chips × noise
//! ([`manifest::Manifest`]); [`manifest::load_manifest`] parses it. The sweep
//! examples consume the manifest directly; [`sweep::score_program`] is the shared
//! distance-sweep scorer + CSV row they emit.

use thiserror::Error;

pub mod manifest;
pub mod sweep;

pub use manifest::{load_manifest, ChipSpec, CircuitSpec, Manifest, NoiseConfig};
pub use sweep::{score_program, SweepRow};

#[derive(Debug, Error)]
pub enum BenchError {
    #[error("io error reading {path}: {msg}")]
    Io { path: String, msg: String },
    #[error("toml parse error: {0}")]
    Toml(String),
    #[error("qasm parse error: {0}")]
    Qasm(String),
    #[error("invalid chip: {0}")]
    Chip(String),
}
