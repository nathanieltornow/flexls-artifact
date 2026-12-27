//! Self-contained JSON artifacts for compiled slide programs.
//!
//! One document stores the input [`Circuit`], the compiled [`PhysicalOp`]
//! sequence, and free-form metadata. Downstream tools (certify, replay,
//! LER) work directly off the file.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::eval::lattice_extent;
use crate::ir::certify::{certify, CertificationError};
use crate::ir::circuit::Circuit;
use crate::ir::physical::PhysicalOp;
use crate::ir::state::{LatticeState, LatticeStateError, Rigor};

/// Format tag written into (and required of) every artifact.
pub const FORMAT: &str = "rushhour/v2";

#[derive(Debug, Error)]
pub enum ArtifactError {
    #[error("io error on {path}: {msg}")]
    Io { path: String, msg: String },
    #[error("malformed artifact: {0}")]
    Format(String),
    #[error("not a {expected} artifact (got {found:?})")]
    WrongFormat {
        expected: &'static str,
        found: Option<String>,
    },
    #[error("lattice state error during replay: {0}")]
    Replay(#[from] LatticeStateError),
    #[error("certification failed: {0}")]
    Certification(#[from] CertificationError),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgramArtifact {
    pub format: String,
    pub circuit: Circuit,
    pub ops: Vec<PhysicalOp>,
    #[serde(default)]
    pub meta: serde_json::Map<String, serde_json::Value>,
}

impl ProgramArtifact {
    pub fn new(
        circuit: Circuit,
        ops: Vec<PhysicalOp>,
        meta: serde_json::Map<String, serde_json::Value>,
    ) -> Self {
        Self {
            format: FORMAT.to_string(),
            circuit,
            ops,
            meta,
        }
    }
}

/// Schedule quantities recovered by replaying an artifact's ops.
#[derive(Debug, Clone)]
pub struct ReplaySummary {
    pub timespan: f64,
    /// Sum over ops of `|operands| * duration` — total tile-time consumed.
    pub busy_tile_time: f64,
    pub op_counts: HashMap<&'static str, usize>,
}

/// Write `artifact` to `path` atomically (write to `path.tmp` then rename).
pub fn save_program(path: &Path, artifact: &ProgramArtifact) -> Result<PathBuf, ArtifactError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| ArtifactError::Io {
                path: parent.display().to_string(),
                msg: e.to_string(),
            })?;
        }
    }
    let serialized = serde_json::to_string(artifact)
        .map_err(|e| ArtifactError::Format(format!("serialize: {e}")))?;
    let tmp = tmp_path(path);
    fs::write(&tmp, &serialized).map_err(|e| ArtifactError::Io {
        path: tmp.display().to_string(),
        msg: e.to_string(),
    })?;
    fs::rename(&tmp, path).map_err(|e| ArtifactError::Io {
        path: path.display().to_string(),
        msg: e.to_string(),
    })?;
    Ok(path.to_path_buf())
}

fn tmp_path(path: &Path) -> PathBuf {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    PathBuf::from(tmp)
}

pub fn load_program(path: &Path) -> Result<ProgramArtifact, ArtifactError> {
    let bytes = fs::read(path).map_err(|e| ArtifactError::Io {
        path: path.display().to_string(),
        msg: e.to_string(),
    })?;
    let artifact: ProgramArtifact = serde_json::from_slice(&bytes)
        .map_err(|e| ArtifactError::Format(format!("deserialize: {e}")))?;
    if artifact.format != FORMAT {
        return Err(ArtifactError::WrongFormat {
            expected: FORMAT,
            found: Some(artifact.format),
        });
    }
    Ok(artifact)
}

/// Run translation validation on a loaded artifact. Artifacts may be lifted
/// from external routers with their own boundary-orientation conventions, so
/// replay runs at [`Rigor::Structural`].
pub fn certify_program(artifact: &ProgramArtifact) -> Result<(), ArtifactError> {
    let (n, m) = lattice_extent(&artifact.ops);
    certify(
        &artifact.ops,
        &artifact.circuit.to_dag(),
        n,
        m,
        Rigor::Structural,
    )?;
    Ok(())
}

/// Re-run the ops through a fresh lattice and collect schedule metrics.
///
/// Structural validity is checked en route (the replay surfaces any
/// [`LatticeStateError`] in a corrupt program).
pub fn replay_program(artifact: &ProgramArtifact) -> Result<ReplaySummary, ArtifactError> {
    use crate::ir::dag::Operation;
    let (n, m) = lattice_extent(&artifact.ops);
    let mut state = LatticeState::new(n, m)?;
    let mut busy = 0.0;
    let mut counts: HashMap<&'static str, usize> = HashMap::new();
    for op in &artifact.ops {
        state.apply(op)?;
        busy += op.operands().len() as f64 * op.duration();
        *counts.entry(op_name(op)).or_insert(0) += 1;
    }
    Ok(ReplaySummary {
        timespan: state.timespan(),
        busy_tile_time: busy,
        op_counts: counts,
    })
}

fn op_name(op: &PhysicalOp) -> &'static str {
    match op {
        PhysicalOp::Alloc { .. } => "alloc",
        PhysicalOp::Free { .. } => "free",
        PhysicalOp::H { .. } => "h",
        PhysicalOp::X { .. } => "x",
        PhysicalOp::Z { .. } => "z",
        PhysicalOp::CultivateMagic { .. } => "cultivate_magic",
        PhysicalOp::PrepareY { .. } => "prepare_y",
        PhysicalOp::MeasureY { .. } => "measure_y",
        PhysicalOp::Move { .. } => "move",
        PhysicalOp::Rotate { .. } => "rotate",
        PhysicalOp::Reconfigure { .. } => "reconfigure",
        PhysicalOp::Cnot { .. } => "cnot",
        PhysicalOp::BellPrep { .. } => "bell_prep",
        PhysicalOp::TeleCnot { .. } => "tele_cnot",
        PhysicalOp::T { .. } => "t",
        PhysicalOp::S { .. } => "s",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::compile;
    use crate::ir::logical::{LogicalOp, LogicalQubit};

    fn sample_artifact() -> ProgramArtifact {
        let mut c = Circuit::new(4);
        c.push(LogicalOp::h(LogicalQubit(0))).unwrap();
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
            .unwrap();
        c.push(LogicalOp::t(LogicalQubit(1))).unwrap();
        let result = compile(&c, 3, 3).unwrap();
        let mut meta = serde_json::Map::new();
        meta.insert("n".into(), serde_json::Value::Number(2.into()));
        meta.insert("m".into(), serde_json::Value::Number(2.into()));
        ProgramArtifact::new(c, result, meta)
    }

    #[test]
    fn json_roundtrip() {
        let a = sample_artifact();
        let json = serde_json::to_string(&a).unwrap();
        let back: ProgramArtifact = serde_json::from_str(&json).unwrap();
        assert_eq!(back.format, FORMAT);
        assert_eq!(back.ops.len(), a.ops.len());
        assert_eq!(back.circuit, a.circuit);
        assert_eq!(back.meta.get("n").and_then(|v| v.as_u64()), Some(2));
    }

    #[test]
    fn save_and_load_to_disk() {
        let dir =
            std::env::temp_dir().join(format!("rushhour-artifact-test-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("prog.json");
        let a = sample_artifact();
        save_program(&path, &a).unwrap();
        let loaded = load_program(&path).unwrap();
        assert_eq!(loaded.ops.len(), a.ops.len());
        // Cleanup.
        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }

    #[test]
    fn certify_program_passes_for_freshly_compiled() {
        let a = sample_artifact();
        certify_program(&a).unwrap();
    }

    #[test]
    fn replay_program_returns_summary() {
        let a = sample_artifact();
        let summary = replay_program(&a).unwrap();
        assert!(summary.timespan > 0.0);
        assert!(summary.op_counts.contains_key("alloc"));
    }

    #[test]
    fn load_rejects_wrong_format_tag() {
        let mut a = sample_artifact();
        a.format = "rushhour/v999".into();
        let json = serde_json::to_string(&a).unwrap();
        let dir =
            std::env::temp_dir().join(format!("rushhour-artifact-bad-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("bad.json");
        fs::write(&path, &json).unwrap();
        let err = load_program(&path).unwrap_err();
        assert!(matches!(err, ArtifactError::WrongFormat { .. }));
        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }
}
