//! Physical-layer operations over `PhysicalQubit` (patch) resources.
//!
//! Operations include the patches they actually touch (corridor path, magic
//! patch, |Y> patch); these appear in `operands` so the DAG's resource-driven
//! edge derivation captures the true dependency structure. Per-op durations are
//! defined once in [`Operation::duration`].

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::ir::dag::Operation;
use crate::ir::logical::LogicalQubit;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PhysicalQubit {
    pub x: i32,
    pub y: i32,
}

impl PhysicalQubit {
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
    pub const fn id(self) -> (i32, i32) {
        (self.x, self.y)
    }
}

impl From<(i32, i32)> for PhysicalQubit {
    fn from((x, y): (i32, i32)) -> Self {
        Self { x, y }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Rotation {
    Xz,
    Zx,
}

impl Rotation {
    pub fn flip(self) -> Self {
        match self {
            Rotation::Xz => Rotation::Zx,
            Rotation::Zx => Rotation::Xz,
        }
    }

    /// The edge pair hosting the logical X boundary under this rotation.
    pub fn x_pair(self) -> EdgePair {
        match self {
            Rotation::Xz => EdgePair::We,
            Rotation::Zx => EdgePair::Ns,
        }
    }

    /// The edge pair hosting the logical Z boundary under this rotation.
    pub fn z_pair(self) -> EdgePair {
        match self {
            Rotation::Xz => EdgePair::Ns,
            Rotation::Zx => EdgePair::We,
        }
    }
}

/// How a Bell pair is realized in one surgery round; each realization
/// constrains the prep geometry differently.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BellKind {
    /// Initialize one width-one strip patch in |+> and measure out its
    /// interior: the ends stay entangled. A single patch's boundary typing
    /// propagates through every corner, so the end orientations are tied —
    /// `rot_a != rot_b` exactly when the strip turns an odd number of times,
    /// and the strip must be simple (no branches, no self-adjacency).
    Split,
    /// Initialize two independent patches in |+>|+> and measure ZZ through
    /// the connecting corridor: the orientations are free, but the corridor
    /// must contact each half on its Z boundary.
    MergeZz,
    /// Initialize |0>|0> and measure XX: like [`MergeZz`](BellKind::MergeZz)
    /// with the corridor contacting each half's X boundary.
    MergeXx,
}

/// The two opposite patch edges a boundary occupies. Frame-invariant: the
/// geometry's `(row, col)` frame and the IR's `(x, y)` frame disagree on which
/// member of a pair is "north", but agree on the pair itself, so pair-level
/// boundary checks hold in either frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EdgePair {
    /// Boundary on the W/E edges.
    We,
    /// Boundary on the N/S edges.
    Ns,
}

impl EdgePair {
    /// The two cells flanking `p` across this edge pair.
    pub fn cells_of(self, p: PhysicalQubit) -> [PhysicalQubit; 2] {
        match self {
            EdgePair::We => [
                PhysicalQubit::new(p.x - 1, p.y),
                PhysicalQubit::new(p.x + 1, p.y),
            ],
            EdgePair::Ns => [
                PhysicalQubit::new(p.x, p.y - 1),
                PhysicalQubit::new(p.x, p.y + 1),
            ],
        }
    }
}

/// Eight unit-cell directions. `+x` is east, `+y` is north.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Direction {
    N,
    S,
    E,
    W,
    Ne,
    Nw,
    Se,
    Sw,
}

impl Direction {
    pub const fn offset(self) -> (i32, i32) {
        match self {
            Direction::N => (0, 1),
            Direction::S => (0, -1),
            Direction::E => (1, 0),
            Direction::W => (-1, 0),
            Direction::Ne => (1, 1),
            Direction::Nw => (-1, 1),
            Direction::Se => (1, -1),
            Direction::Sw => (-1, -1),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum PhysicalOp {
    Alloc {
        qubit: LogicalQubit,
        patch: PhysicalQubit,
        rotation: Rotation,
    },
    Free {
        patch: PhysicalQubit,
    },
    H {
        patch: PhysicalQubit,
    },
    X {
        patch: PhysicalQubit,
    },
    Z {
        patch: PhysicalQubit,
    },
    CultivateMagic {
        patch: PhysicalQubit,
    },
    PrepareY {
        patch: PhysicalQubit,
    },
    /// Y-basis measurement of a consumed magic patch — the conditional Clifford
    /// correction that completes a T teleportation. Reserved worst-case (always
    /// emitted; the correction fires ~50% of the time at runtime) and frees the
    /// patch. Carries no forward data dependency, so the corrected qubit's
    /// critical path is unaffected (the correction is frame-tracked).
    MeasureY {
        patch: PhysicalQubit,
    },
    Move {
        source: PhysicalQubit,
        dest: PhysicalQubit,
        path: BTreeSet<PhysicalQubit>,
    },
    /// Rotate a patch's boundaries a quarter turn in place (X and Z swap edge
    /// pairs) through one adjacent free cell: expand into it, move the corners
    /// along the enlarged patch, contract back — three code-deformation rounds
    /// (Litinski, arXiv:1808.02892, Fig. 6). Logical identity: only the tracked
    /// [`Rotation`] flips.
    Rotate {
        patch: PhysicalQubit,
        via: PhysicalQubit,
    },
    Reconfigure {
        moves: BTreeSet<(PhysicalQubit, Direction)>,
    },
    /// A CNOT realized through a corridor ancilla: the corridor merges with the
    /// control's Z boundary and the target's X boundary (two merge rounds).
    Cnot {
        control: PhysicalQubit,
        target: PhysicalQubit,
        path: BTreeSet<PhysicalQubit>,
    },
    /// Prepare a Bell pair at `a` and `b`, joined through the free cells of
    /// `path` (held only for the one prep round). The halves can be born
    /// arbitrarily far apart, wherever a free path connects them; they are
    /// ordinary movable occupants until a [`TeleCnot`](PhysicalOp::TeleCnot)
    /// consumes them. `kind` names the realization, which fixes what the
    /// geometry must satisfy (see [`BellKind`]).
    BellPrep {
        a: PhysicalQubit,
        b: PhysicalQubit,
        path: BTreeSet<PhysicalQubit>,
        rot_a: Rotation,
        rot_b: Rotation,
        kind: BellKind,
    },
    /// A CNOT teleported through a Bell pair: one merge region measures ZZ
    /// against the control's Z boundary through `ctrl_half`, a disjoint region
    /// measures XX against the target's X boundary through `tgt_half` — the
    /// two act on different patches, so both run in one round, after which the
    /// halves are measured out and the outcome Paulis join the frame. The
    /// prep's anticommuting structure is what a corridor CNOT spends its
    /// second round on; here it was paid off the critical path.
    TeleCnot {
        control: PhysicalQubit,
        ctrl_half: PhysicalQubit,
        tgt_half: PhysicalQubit,
        target: PhysicalQubit,
        ctrl_path: BTreeSet<PhysicalQubit>,
        tgt_path: BTreeSet<PhysicalQubit>,
    },
    T {
        target: PhysicalQubit,
        magic: PhysicalQubit,
        path: BTreeSet<PhysicalQubit>,
        adjoint: bool,
    },
    S {
        target: PhysicalQubit,
        y_patch: PhysicalQubit,
        path: BTreeSet<PhysicalQubit>,
        adjoint: bool,
    },
}

impl PhysicalOp {
    /// Source -> destination map for a Reconfigure (panics on other variants).
    pub fn reconfigure_destinations(
        moves: &BTreeSet<(PhysicalQubit, Direction)>,
    ) -> impl Iterator<Item = (PhysicalQubit, PhysicalQubit)> + '_ {
        moves.iter().map(|&(p, d)| {
            let (dx, dy) = d.offset();
            (p, PhysicalQubit::new(p.x + dx, p.y + dy))
        })
    }

    /// Duration in logical timesteps with `CultivateMagic` priced at
    /// `cult_rounds` — the scheduling occupancy of a cultivation, which is
    /// distance-dependent ([`crate::ler::NoiseParams::cult_occupancy_rounds`]).
    /// Every other op keeps its fixed duration. The compile and eval paths
    /// thread one `cult_rounds` end to end; [`Operation::duration`] is this at
    /// the legacy occupancy of 2.0.
    pub fn duration_with(&self, cult_rounds: f64) -> f64 {
        match self {
            PhysicalOp::Alloc { .. }
            | PhysicalOp::Free { .. }
            | PhysicalOp::H { .. }
            | PhysicalOp::X { .. }
            | PhysicalOp::Z { .. } => 0.0,
            PhysicalOp::PrepareY { .. } => 0.5,
            PhysicalOp::MeasureY { .. } => measy_rounds(),
            PhysicalOp::Move { .. } | PhysicalOp::Reconfigure { .. } => reconf_rounds(),
            PhysicalOp::T { .. }
            | PhysicalOp::S { .. }
            | PhysicalOp::TeleCnot { .. }
            | PhysicalOp::BellPrep { .. } => 1.0,
            PhysicalOp::Cnot { .. } => 2.0,
            PhysicalOp::CultivateMagic { .. } => cult_rounds,
            PhysicalOp::Rotate { .. } => 3.0,
        }
    }
}

/// Rounds one unit slide occupies (`Move` and `Reconfigure` alike). The
/// default `1.0` is the fast-walking rate the paper assumes; the
/// `RUSHHOUR_RECONF_ROUNDS` environment variable overrides it once per
/// process, e.g. `2` for the proven McEwen--Bacon--Gidney rate in
/// sensitivity arms. Read exactly once; arms run as separate processes.
pub fn reconf_rounds() -> f64 {
    static ROUNDS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *ROUNDS.get_or_init(|| {
        std::env::var("RUSHHOUR_RECONF_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0)
    })
}

/// Rounds a `MeasureY` occupies — the conditional `S` correction that follows
/// a `T` teleportation, reserved worst-case on the magic ancilla patch. The
/// default `0.5` matches `PrepareY`; the `RUSHHOUR_MEASY_ROUNDS` environment
/// variable overrides it once per process, e.g. `0` to price the correction as
/// free in sensitivity arms. Read exactly once; arms run as separate processes.
pub fn measy_rounds() -> f64 {
    static ROUNDS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *ROUNDS.get_or_init(|| {
        std::env::var("RUSHHOUR_MEASY_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5)
    })
}

impl Operation for PhysicalOp {
    type Resource = PhysicalQubit;

    fn operands(&self) -> SmallVec<[PhysicalQubit; 4]> {
        let mut out: SmallVec<[PhysicalQubit; 4]> = SmallVec::new();
        match self {
            PhysicalOp::Alloc { patch, .. }
            | PhysicalOp::Free { patch }
            | PhysicalOp::H { patch }
            | PhysicalOp::X { patch }
            | PhysicalOp::Z { patch }
            | PhysicalOp::CultivateMagic { patch }
            | PhysicalOp::PrepareY { patch }
            | PhysicalOp::MeasureY { patch } => {
                out.push(*patch);
            }
            PhysicalOp::Move { source, dest, path } => {
                out.push(*source);
                out.push(*dest);
                out.extend(path.iter().copied());
            }
            PhysicalOp::Rotate { patch, via } => {
                out.push(*patch);
                out.push(*via);
            }
            PhysicalOp::Cnot {
                control,
                target,
                path,
            } => {
                out.push(*control);
                out.push(*target);
                out.extend(path.iter().copied());
            }
            PhysicalOp::BellPrep { a, b, path, .. } => {
                out.push(*a);
                out.push(*b);
                out.extend(path.iter().copied());
            }
            PhysicalOp::TeleCnot {
                control,
                ctrl_half,
                tgt_half,
                target,
                ctrl_path,
                tgt_path,
            } => {
                out.push(*control);
                out.push(*ctrl_half);
                out.push(*tgt_half);
                out.push(*target);
                out.extend(ctrl_path.iter().copied());
                out.extend(tgt_path.iter().copied());
            }
            PhysicalOp::T {
                target,
                magic,
                path,
                ..
            } => {
                out.push(*target);
                out.push(*magic);
                out.extend(path.iter().copied());
            }
            PhysicalOp::S {
                target,
                y_patch,
                path,
                ..
            } => {
                out.push(*target);
                out.push(*y_patch);
                out.extend(path.iter().copied());
            }
            PhysicalOp::Reconfigure { moves } => {
                let mut cells: BTreeSet<PhysicalQubit> = BTreeSet::new();
                for &(p, d) in moves {
                    cells.insert(p);
                    let (dx, dy) = d.offset();
                    let dest = PhysicalQubit::new(p.x + dx, p.y + dy);
                    cells.insert(dest);
                    if dx != 0 && dy != 0 {
                        // Diagonal sweep: corner-adjacent cells must be reserved
                        // for the move's interval (DAG conflict-set extension).
                        cells.insert(PhysicalQubit::new(p.x + dx, p.y));
                        cells.insert(PhysicalQubit::new(p.x, p.y + dy));
                    }
                }
                out.extend(cells);
            }
        }
        out
    }

    fn duration(&self) -> f64 {
        self.duration_with(2.0)
    }
}

/// Whether every cell shares a row or shares a column — the corridor is a
/// straight strip. Coordinates may be in either frame.
pub fn collinear(cells: impl IntoIterator<Item = (i32, i32)>) -> bool {
    let mut xs: BTreeSet<i32> = BTreeSet::new();
    let mut ys: BTreeSet<i32> = BTreeSet::new();
    for (x, y) in cells {
        xs.insert(x);
        ys.insert(y);
    }
    xs.len() <= 1 || ys.len() <= 1
}

/// True iff two unit tiles overlap at some instant of a simultaneous move.
///
/// Each tile is a unit square at `p` translating linearly by `v`
/// (components in `{-1, 0, 1}`; `(0, 0)` = stationary) over `t in [0, 1]`.
/// Touching edges/corners (separation exactly 1) do not count.
pub fn moves_collide(p1: (i32, i32), v1: (i32, i32), p2: (i32, i32), v2: (i32, i32)) -> bool {
    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    for axis in 0..2 {
        let d0 = (if axis == 0 { p2.0 - p1.0 } else { p2.1 - p1.1 }) as f64;
        let dv = (if axis == 0 { v2.0 - v1.0 } else { v2.1 - v1.1 }) as f64;
        if dv == 0.0 {
            if d0.abs() >= 1.0 {
                return false;
            }
            continue;
        }
        let t1 = (-1.0 - d0) / dv;
        let t2 = (1.0 - d0) / dv;
        let (lo_axis, hi_axis) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
        if lo_axis > lo {
            lo = lo_axis;
        }
        if hi_axis < hi {
            hi = hi_axis;
        }
    }
    lo < hi
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_flips() {
        assert_eq!(Rotation::Xz.flip(), Rotation::Zx);
        assert_eq!(Rotation::Zx.flip(), Rotation::Xz);
    }

    #[test]
    fn direction_offsets() {
        assert_eq!(Direction::N.offset(), (0, 1));
        assert_eq!(Direction::Sw.offset(), (-1, -1));
    }

    #[test]
    fn alloc_duration_and_operands() {
        let op = PhysicalOp::Alloc {
            qubit: LogicalQubit(0),
            patch: PhysicalQubit::new(1, 2),
            rotation: Rotation::Xz,
        };
        assert_eq!(op.duration(), 0.0);
        assert_eq!(op.operands().as_slice(), &[PhysicalQubit::new(1, 2)]);
    }

    #[test]
    fn cnot_operands_include_path() {
        let mut path = BTreeSet::new();
        path.insert(PhysicalQubit::new(0, 1));
        path.insert(PhysicalQubit::new(1, 1));
        let op = PhysicalOp::Cnot {
            control: PhysicalQubit::new(0, 0),
            target: PhysicalQubit::new(2, 2),
            path,
        };
        assert_eq!(op.duration(), 2.0);
        let ops = op.operands();
        assert!(ops.contains(&PhysicalQubit::new(0, 0)));
        assert!(ops.contains(&PhysicalQubit::new(2, 2)));
        assert!(ops.contains(&PhysicalQubit::new(0, 1)));
        assert!(ops.contains(&PhysicalQubit::new(1, 1)));
    }

    #[test]
    fn reconfigure_diagonal_adds_corner_cells() {
        let mut moves = BTreeSet::new();
        moves.insert((PhysicalQubit::new(0, 0), Direction::Ne));
        let op = PhysicalOp::Reconfigure { moves };
        let ops = op.operands();
        // Source, dest, and both corners.
        assert!(ops.contains(&PhysicalQubit::new(0, 0)));
        assert!(ops.contains(&PhysicalQubit::new(1, 1))); // dest
        assert!(ops.contains(&PhysicalQubit::new(1, 0))); // x-corner
        assert!(ops.contains(&PhysicalQubit::new(0, 1))); // y-corner
    }

    #[test]
    fn moves_collide_same_velocity_never_collide() {
        assert!(!moves_collide((0, 0), (1, 0), (1, 0), (1, 0)));
    }

    #[test]
    fn moves_collide_head_on_swap() {
        assert!(moves_collide((0, 0), (1, 0), (1, 0), (-1, 0)));
    }

    #[test]
    fn moves_collide_touching_edges_dont_count() {
        // Stationary tiles 2 apart.
        assert!(!moves_collide((0, 0), (0, 0), (2, 0), (0, 0)));
    }

    #[test]
    fn json_tolerates_legacy_merge_field() {
        // Artifacts written before the merge-kind field was dropped carry it;
        // deserialization ignores it.
        let legacy = r#"{"op":"cnot","control":{"x":0,"y":0},"target":{"x":2,"y":0},
            "path":[{"x":1,"y":0}],"merge":"same_boundary"}"#;
        let op: PhysicalOp = serde_json::from_str(legacy).unwrap();
        assert!(matches!(op, PhysicalOp::Cnot { .. }));
    }

    #[test]
    fn json_roundtrip_alloc() {
        let op = PhysicalOp::Alloc {
            qubit: LogicalQubit(7),
            patch: PhysicalQubit::new(3, 4),
            rotation: Rotation::Zx,
        };
        let s = serde_json::to_string(&op).unwrap();
        let back: PhysicalOp = serde_json::from_str(&s).unwrap();
        assert_eq!(op, back);
    }
}
