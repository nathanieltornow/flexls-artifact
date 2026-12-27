//! TOML manifest describing a benchmark suite: circuits × chips × noise.

use std::path::Path;

use serde::Deserialize;

use crate::ler::NoiseParams;

use super::BenchError;

#[derive(Debug, Deserialize)]
pub struct Manifest {
    /// Base directory the circuit `path`s resolve against. Overridden at
    /// runtime by `$CIRCUIT_ROOT`. Any directory of Clifford+T QASM works;
    /// the canonical default is the ftbench-ct submodule's `cliffordt/` set.
    pub circuit_root: String,
    #[serde(default = "default_d_min")]
    pub d_min: u32,
    #[serde(default = "default_d_max")]
    pub d_max: u32,
    pub noise: NoiseConfig,
    // physical chips
    #[serde(rename = "chip", default)]
    pub chips: Vec<ChipSpec>,
    #[serde(rename = "circuit")]
    pub circuits: Vec<CircuitSpec>,
}

#[derive(Debug, Deserialize)]
pub struct NoiseConfig {
    #[serde(default = "default_p_phys")]
    pub p_phys: f64,
    #[serde(default = "default_p_mag")]
    pub p_mag: f64,
    #[serde(default)]
    pub p_y: f64,
    #[serde(default = "default_p_th")]
    pub p_th: f64,
    #[serde(default = "default_c_cyc")]
    pub c_cyc: f64,
    #[serde(default = "default_t_cyc")]
    pub t_cyc_s: f64,
    #[serde(default = "default_t_react")]
    pub t_react_s: f64,
    #[serde(default)]
    pub p_move: f64,
    #[serde(default = "default_kappa")]
    pub kappa_merge: f64,
    /// Fixed cultivation pricing (see [`NoiseParams::legacy_cultivation`]).
    #[serde(default)]
    pub legacy_cultivation: bool,
}

impl NoiseConfig {
    pub fn into_params(&self) -> NoiseParams {
        NoiseParams {
            p_phys: self.p_phys,
            p_mag: self.p_mag,
            p_y: self.p_y,
            p_th: self.p_th,
            c_cyc: self.c_cyc,
            t_cyc_s: self.t_cyc_s,
            t_react_s: self.t_react_s,
            p_move: self.p_move,
            kappa_merge: self.kappa_merge,
            legacy_cultivation: self.legacy_cultivation,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChipSpec {
    pub name: String,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Deserialize)]
pub struct CircuitSpec {
    pub name: String,
    pub path: String,
}

pub fn load_manifest(path: &Path) -> Result<Manifest, BenchError> {
    let src = std::fs::read_to_string(path).map_err(|e| BenchError::Io {
        path: path.display().to_string(),
        msg: e.to_string(),
    })?;
    toml::from_str(&src).map_err(|e| BenchError::Toml(e.to_string()))
}

fn default_d_min() -> u32 {
    3
}
fn default_d_max() -> u32 {
    21
}
fn default_p_phys() -> f64 {
    1e-3
}
fn default_p_mag() -> f64 {
    1e-6
}
fn default_p_th() -> f64 {
    0.01
}
fn default_c_cyc() -> f64 {
    0.03
}
fn default_t_cyc() -> f64 {
    1e-6
}
fn default_t_react() -> f64 {
    10e-6
}
fn default_kappa() -> f64 {
    1.0
}
