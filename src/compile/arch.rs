//! Architecture pass: choose the patch grid a circuit compiles on.
//!
//! The first of four passes. It answers only "what grid?" — a fixed hardware
//! target ([`Arch::Chip`], [`Arch::Grid`]) caps the grid at a known size; the
//! unbounded target ([`Arch::Free`]) leaves the [layout pass](crate::compile::layout)
//! free to derive a minimal region from the circuit. The output is a [`Bound`]: the
//! largest grid the layout may use, the surface-code distance to carry downstream,
//! and whether that grid is a hard target to fill or merely an upper limit.

use crate::compile::error::CompileError;

/// Distance stamped on the [`LogicalArch`](crate::arch::LogicalArch) returned by the
/// distance-independent targets ([`Arch::Free`], [`Arch::Grid`]). The real distance
/// is assigned downstream at scoring time.
pub const PLACEHOLDER_D: u32 = 3;

/// Upper grid side for the unbounded target — large enough that the layout's derived
/// region is the binding constraint, never this cap.
pub const MAX_SIDE: u32 = 4096;

/// What the architecture pass hands the layout pass: the patch-grid bound to lay out
/// within. `fixed` distinguishes a hardware target the layout fills (`Grid`/`Chip`)
/// from the unbounded target it derives a minimal region within (`Free`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bound {
    /// Largest patch grid the layout may use.
    pub max_n: u32,
    pub max_m: u32,
    /// Surface-code distance carried to the [`LogicalArch`](crate::arch::LogicalArch).
    pub d: u32,
    /// `true` for a fixed hardware grid the layout fills; `false` for the unbounded
    /// target the layout sizes from the circuit.
    pub fixed: bool,
}

/// How the architecture pass picks the patch grid for a circuit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    /// A fixed `n x m` patch grid; the layout fills it.
    Grid { n: u32, m: u32 },
    /// The largest grid carved from a physical chip at distance `d`
    /// ([`derive_logical`](crate::arch::derive_logical)); the layout fills it.
    Chip { width: u32, height: u32, d: u32 },
    /// No hardware bound; the layout derives a minimal region from the circuit.
    Free,
}

impl Arch {
    /// The grid bound the layout pass lays out within.
    pub fn bound(&self) -> Result<Bound, CompileError> {
        match *self {
            Arch::Grid { n, m } => {
                if n < 2 || m < 2 {
                    return Err(CompileError::GridTooSmall { n, m });
                }
                Ok(Bound {
                    max_n: n,
                    max_m: m,
                    d: PLACEHOLDER_D,
                    fixed: true,
                })
            }
            Arch::Chip { width, height, d } => {
                let phys = crate::arch::PhysicalArch::new(width, height)
                    .map_err(|e| CompileError::internal(e.to_string()))?;
                let derived = crate::arch::derive_logical(&phys, d)
                    .map_err(|e| CompileError::internal(e.to_string()))?;
                Ok(Bound {
                    max_n: derived.n,
                    max_m: derived.m,
                    d,
                    fixed: true,
                })
            }
            Arch::Free => Ok(Bound {
                max_n: MAX_SIDE,
                max_m: MAX_SIDE,
                d: PLACEHOLDER_D,
                fixed: false,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_is_unbounded_and_derives() {
        let b = Arch::Free.bound().unwrap();
        assert!(!b.fixed);
        assert_eq!((b.max_n, b.max_m), (MAX_SIDE, MAX_SIDE));
    }

    #[test]
    fn grid_caps_at_its_size() {
        let b = Arch::Grid { n: 5, m: 7 }.bound().unwrap();
        assert!(b.fixed);
        assert_eq!((b.max_n, b.max_m, b.d), (5, 7, PLACEHOLDER_D));
    }

    #[test]
    fn grid_rejects_degenerate_size() {
        let err = Arch::Grid { n: 1, m: 4 }.bound().unwrap_err();
        assert!(matches!(err, CompileError::GridTooSmall { .. }));
    }

    #[test]
    fn chip_matches_derive_logical() {
        let b = Arch::Chip {
            width: 40,
            height: 32,
            d: 3,
        }
        .bound()
        .unwrap();
        let phys = crate::arch::PhysicalArch::new(40, 32).unwrap();
        let derived = crate::arch::derive_logical(&phys, 3).unwrap();
        assert_eq!((b.max_n, b.max_m, b.d), (derived.n, derived.m, 3));
        assert!(b.fixed);
    }
}
