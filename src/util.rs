//! Small standalone helpers.

use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("{0}")]
pub struct UtilError(pub String);

impl UtilError {
    fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

/// Pack `n_qubits` into an `n x m` grid (`n <= m`, both `>= 2`) minimising waste.
/// Ties on waste break toward the squarest grid (smallest `|n - m|`).
pub fn best_grid(n_qubits: u32) -> Result<(u32, u32, u32), UtilError> {
    if n_qubits < 4 {
        return Err(UtilError::new(format!(
            "need >= 4 qubits for a non-degenerate grid, got {n_qubits}"
        )));
    }
    let isqrt = (n_qubits as f64).sqrt() as u32;
    let mut best: Option<(u32, u32, u32, u32)> = None; // (waste, |n-m|, n, m)
    for n in 2..=(isqrt + 1) {
        let m = n_qubits.div_ceil(n).max(2); // ceil(n_qubits / n), at least 2
        let area = n * m;
        let waste = area - n_qubits;
        let diff = m.abs_diff(n);
        let cand = (waste, diff, n, m);
        if best.is_none_or(|b| cand < b) {
            best = Some(cand);
        }
    }
    let (waste, _, n, m) = best.expect("scan range is non-empty for n_qubits >= 4");
    Ok((n, m, waste))
}

/// Largest `n x m` grid of distance-`d` patches that fits on a `data_x * data_y` chip.
pub fn patches_on_chip(data_x: i64, data_y: i64, d: u32) -> Result<(u32, u32), UtilError> {
    if d < 1 {
        return Err(UtilError::new("need distance >= 1, got 0"));
    }
    if data_x < 0 || data_y < 0 {
        return Err(UtilError::new(format!(
            "need a non-negative chip extent, got {data_x} x {data_y}"
        )));
    }
    let dp1 = (d + 1) as i64;
    let nx = ((data_x + 1) / dp1) as u32;
    let ny = ((data_y + 1) / dp1) as u32;
    Ok((nx, ny))
}

/// Inverse of [`patches_on_chip`]: smallest chip holding an `n x m` patch grid.
pub fn min_chip(n: u32, m: u32, d: u32) -> Result<(u32, u32), UtilError> {
    if n < 1 || m < 1 {
        return Err(UtilError::new(format!(
            "need a non-empty patch grid, got {n} x {m}"
        )));
    }
    if d < 1 {
        return Err(UtilError::new("need distance >= 1, got 0"));
    }
    Ok((n * (d + 1) - 1, m * (d + 1) - 1))
}

/// Total physical qubits (data + measure) in a rotated-surface-code fabric.
pub fn fabric_qubits(data_x: u32, data_y: u32) -> Result<u64, UtilError> {
    if data_x < 1 || data_y < 1 {
        return Err(UtilError::new(format!(
            "need a non-empty chip, got {data_x} x {data_y}"
        )));
    }
    Ok(2 * data_x as u64 * data_y as u64 - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_grid_smallest_waste() {
        assert_eq!(best_grid(4).unwrap(), (2, 2, 0));
        assert_eq!(best_grid(6).unwrap(), (2, 3, 0));
        assert_eq!(best_grid(9).unwrap(), (3, 3, 0));
        assert_eq!(best_grid(10).unwrap(), (2, 5, 0));
    }

    #[test]
    fn best_grid_breaks_ties_toward_square() {
        // n_qubits = 16: 4x4 (0) vs 2x8 (0); picks 4x4 for smaller |n-m|.
        assert_eq!(best_grid(16).unwrap(), (4, 4, 0));
    }

    #[test]
    fn best_grid_rejects_small() {
        assert!(best_grid(3).is_err());
    }

    #[test]
    fn patches_on_chip_text() {
        // d=3 -> tile pitch (d+1)=4 across data sites. For 11x11 data:
        // (11+1)/4 = 3 patches per axis.
        assert_eq!(patches_on_chip(11, 11, 3).unwrap(), (3, 3));
    }

    #[test]
    fn min_chip_text() {
        assert_eq!(min_chip(3, 3, 3).unwrap(), (11, 11));
    }

    #[test]
    fn fabric_qubits_text() {
        assert_eq!(fabric_qubits(3, 3).unwrap(), 17); // d=3 textbook
        assert_eq!(fabric_qubits(5, 5).unwrap(), 49); // d=5 textbook
    }
}
