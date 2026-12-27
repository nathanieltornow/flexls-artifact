//! Physical and logical architecture descriptors.
//!
//! A `PhysicalArch` is a raw chip; a `LogicalArch` is the same chip carved into
//! distance-`d` rotated surface-code tiles. Tile pitch is `2 * (d + 1)`
//! physical qubits per side (Beverland et al., arXiv:2211.07629).

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("{0}")]
pub struct ArchError(pub String);

impl ArchError {
    fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PhysicalArch {
    pub width: u32,
    pub height: u32,
}

impl PhysicalArch {
    pub fn new(width: u32, height: u32) -> Result<Self, ArchError> {
        if width == 0 || height == 0 {
            return Err(ArchError::new(format!(
                "PhysicalArch extent must be positive, got {width}x{height}"
            )));
        }
        Ok(Self { width, height })
    }

    pub fn n_qubits(&self) -> u64 {
        self.width as u64 * self.height as u64
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LogicalArch {
    pub n: u32,
    pub m: u32,
    pub d: u32,
}

impl LogicalArch {
    pub fn new(n: u32, m: u32, d: u32) -> Result<Self, ArchError> {
        if n == 0 || m == 0 {
            return Err(ArchError::new(format!(
                "LogicalArch extent must be positive, got {n}x{m}"
            )));
        }
        if d == 0 {
            return Err(ArchError::new("code distance must be positive, got d=0"));
        }
        Ok(Self { n, m, d })
    }

    pub fn n_tiles(&self) -> u64 {
        self.n as u64 * self.m as u64
    }
}

pub fn tile_pitch(d: u32) -> Result<u32, ArchError> {
    if d == 0 {
        return Err(ArchError::new("code distance must be positive, got d=0"));
    }
    Ok(2 * (d + 1))
}

pub fn derive_logical(phys: &PhysicalArch, d: u32) -> Result<LogicalArch, ArchError> {
    let pitch = tile_pitch(d)?;
    let n = phys.height / pitch;
    let m = phys.width / pitch;
    if n == 0 || m == 0 {
        return Err(ArchError::new(format!(
            "PhysicalArch {}x{} too small for d={d} (tile pitch={pitch})",
            phys.width, phys.height
        )));
    }
    LogicalArch::new(n, m, d)
}

pub fn fit_physical(n: u32, m: u32, d: u32) -> Result<PhysicalArch, ArchError> {
    if n == 0 || m == 0 {
        return Err(ArchError::new(format!(
            "tile extent must be positive, got {n}x{m}"
        )));
    }
    let pitch = tile_pitch(d)?;
    PhysicalArch::new(m * pitch, n * pitch)
}

pub fn fit_logical(phys: &PhysicalArch, n_qubits: u32) -> Result<LogicalArch, ArchError> {
    if n_qubits == 0 {
        return Err(ArchError::new("n_qubits must be positive, got 0"));
    }
    let mut best: Option<LogicalArch> = None;
    let mut d: u32 = 3;
    loop {
        let pitch = 2 * (d + 1);
        let n = phys.height / pitch;
        let m = phys.width / pitch;
        if n < 2 || m < 2 || (n - 1) * (m - 1) < n_qubits {
            break;
        }
        best = Some(LogicalArch { n, m, d });
        d += 2;
    }
    best.ok_or_else(|| {
        ArchError::new(format!(
            "PhysicalArch {}x{} cannot fit {n_qubits} data qubits with one row + one column of slack at d >= 3",
            phys.width, phys.height
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_pitch_examples() {
        assert_eq!(tile_pitch(3).unwrap(), 8);
        assert_eq!(tile_pitch(5).unwrap(), 12);
        assert!(tile_pitch(0).is_err());
    }

    #[test]
    fn derive_logical_carves_largest() {
        let phys = PhysicalArch::new(40, 32).unwrap();
        let larch = derive_logical(&phys, 3).unwrap();
        // pitch = 8; m = 40/8 = 5; n = 32/8 = 4
        assert_eq!((larch.n, larch.m), (4, 5));
    }

    #[test]
    fn fit_physical_roundtrip() {
        let phys = fit_physical(4, 5, 3).unwrap();
        assert_eq!((phys.width, phys.height), (40, 32));
    }

    #[test]
    fn rejects_zero_extents() {
        assert!(PhysicalArch::new(0, 4).is_err());
        assert!(LogicalArch::new(2, 0, 3).is_err());
        assert!(LogicalArch::new(2, 2, 0).is_err());
    }

    #[test]
    fn derive_too_small() {
        let phys = PhysicalArch::new(7, 7).unwrap();
        assert!(derive_logical(&phys, 3).is_err());
    }

    #[test]
    fn fit_logical_chooses_largest_d() {
        // For 4 data qubits we need (n-1)*(m-1) >= 4.
        let phys = PhysicalArch::new(40, 32).unwrap();
        let larch = fit_logical(&phys, 4).unwrap();
        // At d=3 we have 4x5 (12 slots). At d=5 pitch=12, n=2,m=3 -> 1*2=2 < 4. So d=3 picked.
        assert_eq!(larch.d, 3);
    }
}
