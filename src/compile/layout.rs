//! Layout pass: carve the data region within the architecture's grid bound.
//!
//! The second of four passes. A [`LayoutPass`] takes the [`Bound`] from the
//! [architecture pass](crate::compile::arch) and the circuit's qubit count and
//! shapes the data region — the rectangle of patches the qubits live on — returning
//! a [`Floorplan`]. One row and column of the grid are reserved for the routing
//! corridor, so the data region is at most `(max_n - 1) x (max_m - 1)`.
//!
//! Each pass resolves in one shot; there is no search. On a fixed grid (`Chip`/
//! `Grid`) every pass packs the tightest rectangle that holds the qubits. On the
//! unbounded target each derives its own region from the qubit count: [`Compact`]
//! the smallest near-square, [`Rows`] a fixed-width strip, [`Moat`] a stride-`s`
//! lattice that leaves a free moat around each patch, and [`Density`] the continuous,
//! load-aware footprint<->timestep dial.

use crate::compile::arch::Bound;
use crate::compile::error::CompileError;

/// The data region the router runs on: a `data_n x data_m` rectangle of patches.
/// The full patch grid adds one corridor row and column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Floorplan {
    pub data_n: u32,
    pub data_m: u32,
}

/// Shapes the data region within the architecture's grid bound. Implementors carve
/// one floorplan from the qubit count; new sizing strategies are new types, not a
/// new match arm.
pub trait LayoutPass {
    /// Carve the data region for `nq` qubits within `bound`, or `None` if the bound
    /// is too small to hold them.
    fn floorplan(&self, nq: u32, bound: Bound) -> Option<Floorplan>;

    /// Reject a configuration no grid can satisfy, before any sizing work.
    fn validate(&self) -> Result<(), CompileError> {
        Ok(())
    }
}

/// The smallest near-square rectangle that holds the qubits.
pub struct Compact;

/// A strip `width` patches wide; the rows hold the qubits.
pub struct Rows {
    pub width: u32,
}

impl LayoutPass for Compact {
    fn floorplan(&self, nq: u32, bound: Bound) -> Option<Floorplan> {
        carve(nq, bound, |q, _grid_n, _grid_m| {
            let cap = isqrt_ceil(q);
            tightest_rect(q, cap, cap)
        })
    }
}

impl LayoutPass for Rows {
    fn floorplan(&self, nq: u32, bound: Bound) -> Option<Floorplan> {
        let width = self.width;
        carve(nq, bound, move |q, grid_n, grid_m| {
            let cols = (width - 1).min(grid_m).max(1);
            tightest_rect(q, q.div_ceil(cols).min(grid_n), cols)
        })
    }

    fn validate(&self) -> Result<(), CompileError> {
        if self.width < 2 {
            return Err(CompileError::GridTooSmall {
                n: 2,
                m: self.width,
            });
        }
        Ok(())
    }
}

/// A near-square region sized so a stride-`s` placement fits with a full moat: each
/// of the `~sqrt(q)` patches per side is followed by `s - 1` free cells. The
/// footprint is the *minimal* one that yields a given moat width and grows
/// monotonically with `s`. [`Density`] is the continuous, load-aware generalisation.
pub struct Moat {
    pub stride: u32,
}

impl LayoutPass for Moat {
    fn floorplan(&self, nq: u32, bound: Bound) -> Option<Floorplan> {
        let s = self.stride.max(1);
        carve(nq, bound, move |q, grid_n, grid_m| {
            let side = isqrt_ceil(q); // patches per side
            let span = (side.saturating_sub(1)) * s + 1; // extent incl. the moats
            (span <= grid_n && span <= grid_m).then_some((span, span))
        })
    }
}

/// A square region of area `~rho * qubits`: a packed `ceil(sqrt q)`-side core
/// diluted with evenly spaced free lanes to hit the footprint multiple `rho`. The
/// continuous form of [`Moat`] — `rho = 1` is compact, `rho ~= 4` is a full stride-2
/// moat, and any value between spends a partial free-cell budget. The budget lands
/// where it pays via [`DensityPlacement`](crate::compile::placement::DensityPlacement),
/// which puts the busiest patches against the lanes.
pub struct Density {
    pub rho: f64,
    /// Target data-region aspect ratio `data_n / data_m`, matched to the chip as
    /// `height / width` (since `data_n` maps to the chip height and `data_m` to the
    /// width). `1.0` carves a square; other values match the region to an elongated
    /// chip so the long axis is not abandoned. The footprint area is `~rho * q`.
    pub aspect: f64,
}

impl LayoutPass for Density {
    fn floorplan(&self, nq: u32, bound: Bound) -> Option<Floorplan> {
        let rho = self.rho.max(1.0);
        let aspect = self.aspect;
        carve(nq, bound, move |q, grid_n, grid_m| {
            let base = isqrt_ceil(q);
            if (aspect - 1.0).abs() < 1e-9 {
                // Square chip: the compact-square dial, unchanged.
                let side = ((rho * q as f64).sqrt().ceil() as u32).max(base);
                return (side <= grid_n && side <= grid_m).then_some((side, side));
            }
            // Aspect-matched rectangle: data_n / data_m ~ aspect, area >= rho*q (and
            // >= base^2 so the qubits fit). Ceiling each side keeps the product >= area.
            let area = (rho * q as f64).max((base * base) as f64);
            let data_n = ((area * aspect).sqrt().ceil() as u32).max(1);
            let data_m = ((area / aspect).sqrt().ceil() as u32).max(1);
            (data_n <= grid_n && data_m <= grid_m).then_some((data_n, data_m))
        })
    }
}

/// Take the whole usable region as the data region: on a fixed grid the data region
/// is the full `(max_n - 1) x (max_m - 1)` (minus the corridor), so the qubits spread
/// across every patch the chip affords. The dual of the packing layouts — instead of
/// the tightest rectangle that holds `q`, the loosest the grid permits. The
/// [`DensityPlacement`](crate::compile::placement::DensityPlacement) then opens free
/// lanes across that region, so a larger grid yields more routing corridors.
pub struct Fill;

impl LayoutPass for Fill {
    fn floorplan(&self, nq: u32, bound: Bound) -> Option<Floorplan> {
        carve_full(nq, bound, |q, grid_n, grid_m| {
            (q <= grid_n * grid_m).then_some((grid_n, grid_m))
        })
    }
}

/// A data region of exactly `data_n x data_m`, chosen top-down. The size is the
/// dial — unlike [`Moat`]/[`Density`], which derive the region from a spacing, this
/// names the rectangle directly. Clamped to the grid and to at least the area that
/// holds the qubits; `None` if even the clamped rectangle cannot. Pairs with
/// [`EvenPlacement`](crate::compile::placement::EvenPlacement), which spreads the
/// qubits evenly across it. `Fill` is the `(grid_n, grid_m)` special case.
pub struct Rect {
    pub data_n: u32,
    pub data_m: u32,
}

impl LayoutPass for Rect {
    fn floorplan(&self, nq: u32, bound: Bound) -> Option<Floorplan> {
        let (want_n, want_m) = (self.data_n, self.data_m);
        carve_full(nq, bound, move |q, grid_n, grid_m| {
            let dn = want_n.clamp(1, grid_n);
            let dm = want_m.clamp(1, grid_m);
            (dn * dm >= q).then_some((dn, dm))
        })
    }
}

/// Shared floorplan scaffold: reserve the corridor row and column, then on a fixed
/// grid pack the tightest rectangle within the whole bound, or on the unbounded
/// target hand the usable area `(q, grid_n, grid_m)` to `derive`.
fn carve(
    nq: u32,
    bound: Bound,
    derive: impl FnOnce(u32, u32, u32) -> Option<(u32, u32)>,
) -> Option<Floorplan> {
    let q = nq.max(1);
    let grid_n = bound.max_n.checked_sub(1)?;
    let grid_m = bound.max_m.checked_sub(1)?;
    if grid_n < 1 || grid_m < 1 {
        return None;
    }
    let (data_n, data_m) = if bound.fixed {
        tightest_rect(q, grid_n, grid_m)?
    } else {
        derive(q, grid_n, grid_m)?
    };
    Some(Floorplan { data_n, data_m })
}

/// Like [`carve`], but always hands the usable area `(q, grid_n, grid_m)` to
/// `derive` — even on a fixed grid. A layout that wants the whole grid rather than
/// the tightest packing of it uses this scaffold.
fn carve_full(
    nq: u32,
    bound: Bound,
    derive: impl FnOnce(u32, u32, u32) -> Option<(u32, u32)>,
) -> Option<Floorplan> {
    let q = nq.max(1);
    let grid_n = bound.max_n.checked_sub(1)?;
    let grid_m = bound.max_m.checked_sub(1)?;
    if grid_n < 1 || grid_m < 1 {
        return None;
    }
    let (data_n, data_m) = derive(q, grid_n, grid_m)?;
    Some(Floorplan { data_n, data_m })
}

/// Smallest `dn x dm` rectangle with `dn * dm >= q` within `(max_n, max_m)`,
/// squarest on ties. `None` if even the full bound cannot hold `q`.
fn tightest_rect(q: u32, max_n: u32, max_m: u32) -> Option<(u32, u32)> {
    let mut best: Option<(u32, u32, u32, u32)> = None;
    for dn in 1..=max_n {
        let dm = q.div_ceil(dn);
        if dm < 1 || dm > max_m {
            continue;
        }
        let cand = (dn * dm, dn.abs_diff(dm), dn, dm);
        if best.is_none_or(|b| (cand.0, cand.1) < (b.0, b.1)) {
            best = Some(cand);
        }
    }
    best.map(|(_, _, dn, dm)| (dn, dm))
}

/// `ceil(sqrt(n))`.
pub(crate) fn isqrt_ceil(n: u32) -> u32 {
    if n == 0 {
        return 0;
    }
    let mut r = (n as f64).sqrt() as u32;
    while r.saturating_mul(r) < n {
        r += 1;
    }
    while r > 0 && (r - 1).saturating_mul(r - 1) >= n {
        r -= 1;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::arch::Arch;

    fn fp(layout: &dyn LayoutPass, arch: Arch, nq: u32) -> Floorplan {
        layout.floorplan(nq, arch.bound().unwrap()).unwrap()
    }

    #[test]
    fn isqrt_ceil_examples() {
        assert_eq!(isqrt_ceil(4), 2);
        assert_eq!(isqrt_ceil(5), 3);
        assert_eq!(isqrt_ceil(10), 4);
    }

    #[test]
    fn compact_is_near_square() {
        let f = fp(&Compact, Arch::Free, 9);
        assert_eq!((f.data_n, f.data_m), (3, 3));
    }

    #[test]
    fn rows_fixes_columns() {
        let f = fp(&Rows { width: 3 }, Arch::Free, 9);
        assert_eq!(f.data_m, 2); // width 3 patches => 2 data columns
    }

    #[test]
    fn moat_is_larger_than_compact() {
        let compact = fp(&Compact, Arch::Free, 9);
        let moat = fp(&Moat { stride: 2 }, Arch::Free, 9);
        assert!(moat.data_n * moat.data_m > compact.data_n * compact.data_m);
    }

    #[test]
    fn fixed_grid_fills_within_bound() {
        let f = fp(&Compact, Arch::Grid { n: 4, m: 4 }, 9);
        assert!(f.data_n <= 3 && f.data_m <= 3 && f.data_n * f.data_m >= 9);
    }

    #[test]
    fn rejects_degenerate_width() {
        assert!(matches!(
            Rows { width: 1 }.validate(),
            Err(CompileError::GridTooSmall { .. })
        ));
    }

    #[test]
    fn moat_sizes_for_a_stride_lattice() {
        // 16 qubits, 4 patches per side at stride 2, each followed by one free cell:
        // data side = (4 - 1) * 2 + 1 = 7.
        let f = fp(&Moat { stride: 2 }, Arch::Free, 16);
        assert_eq!((f.data_n, f.data_m), (7, 7));
    }

    #[test]
    fn moat_footprint_grows_monotonically_with_stride() {
        let two = fp(&Moat { stride: 2 }, Arch::Free, 16).data_n;
        let three = fp(&Moat { stride: 3 }, Arch::Free, 16).data_n;
        assert!(three > two);
    }

    #[test]
    fn fill_takes_the_whole_usable_grid() {
        // On a fixed 6x8 grid the usable region is (6-1)x(8-1) = 5x7; Fill returns
        // all of it for any q that fits, where the packing layouts return the
        // tightest rectangle (3x3 for 9 qubits).
        let f = fp(&Fill, Arch::Grid { n: 6, m: 8 }, 9);
        assert_eq!((f.data_n, f.data_m), (5, 7));
        let packed = fp(&Compact, Arch::Grid { n: 6, m: 8 }, 9);
        assert!(f.data_n * f.data_m > packed.data_n * packed.data_m);
    }

    #[test]
    fn fill_rejects_a_grid_too_small_for_the_qubits() {
        // Usable region 5x7 = 35 patches; 36 qubits do not fit.
        assert!(Fill
            .floorplan(36, Arch::Grid { n: 6, m: 8 }.bound().unwrap())
            .is_none());
    }

    #[test]
    fn density_grows_with_rho_from_compact() {
        let compact = fp(&Compact, Arch::Free, 16).data_n;
        let one = fp(
            &Density {
                rho: 1.0,
                aspect: 1.0,
            },
            Arch::Free,
            16,
        )
        .data_n;
        let two = fp(
            &Density {
                rho: 2.0,
                aspect: 1.0,
            },
            Arch::Free,
            16,
        )
        .data_n;
        let four = fp(
            &Density {
                rho: 4.0,
                aspect: 1.0,
            },
            Arch::Free,
            16,
        )
        .data_n;
        assert_eq!(one, compact); // rho 1 is the packed core
        assert!(two > one && four > two); // and dilates monotonically
    }
}
