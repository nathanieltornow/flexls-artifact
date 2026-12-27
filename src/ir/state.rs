//! Lattice state machine + ASAP scheduler for physical ops.
//!
//! A [`LatticeState`] carries an `n x m` spatial bound plus a per-patch
//! occupancy grid whose values are [`Occupant`]. Each [`PhysicalOp`] runs
//! through validate -> schedule -> mutate. Validation is conservative: any
//! operand patch out of bounds, or any pre-condition violation, raises
//! [`LatticeStateError`] without mutating state.

use std::collections::{BTreeSet, HashMap};

use thiserror::Error;

use crate::ir::clock::Clock;
use crate::ir::dag::Operation;
use crate::ir::logical::LogicalQubit;
use crate::ir::physical::{
    collinear, moves_collide, BellKind, Direction, EdgePair, PhysicalOp, PhysicalQubit, Rotation,
};

/// What sits on a patch: a logical data qubit, a magic state, a |Y> state, or
/// one half of a Bell pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Occupant {
    Data(LogicalQubit),
    Magic,
    /// A magic patch whose teleportation merge has fired but whose Y-basis
    /// correction measurement has not yet run. It still occupies the patch (so
    /// the patch cannot be re-cultivated, re-consumed, freed, or moved) until a
    /// `MeasureY` frees it.
    MagicSpent,
    YState,
    /// One half of a Bell pair: the id ties the two halves together so a
    /// teleported CNOT can only consume halves of one pair, and the rotation
    /// records which edge pairs carry the half's X and Z boundaries (fixed at
    /// preparation). Halves are ordinary movable occupants until consumed.
    Bell(u32, Rotation),
}

const NEIGHBOR_OFFSETS: [(i32, i32); 4] = [(0, 1), (0, -1), (1, 0), (-1, 0)];

/// Walk the width-one strip `{a} + path + {b}` from `a` to `b` and count its
/// turns, or `None` if the cells do not form a simple chain between the two
/// ends (branches, gaps, or leftover cells).
fn strip_turns(a: PhysicalQubit, b: PhysicalQubit, path: &BTreeSet<PhysicalQubit>) -> Option<u32> {
    if a == b {
        return None;
    }
    let mut region: BTreeSet<PhysicalQubit> = path.iter().copied().collect();
    region.insert(a);
    region.insert(b);
    if region.len() != path.len() + 2 {
        return None; // a or b duplicated inside the path
    }
    let mut turns = 0u32;
    let mut prev: Option<PhysicalQubit> = None;
    let mut cur = a;
    let mut dir: Option<(i32, i32)> = None;
    let mut visited = 1usize;
    while cur != b {
        let mut next = None;
        for (dx, dy) in NEIGHBOR_OFFSETS {
            let n = PhysicalQubit::new(cur.x + dx, cur.y + dy);
            if Some(n) != prev && region.contains(&n) {
                if next.is_some() {
                    return None; // branch: not a simple strip
                }
                next = Some(n);
            }
        }
        let n = next?;
        let step = (n.x - cur.x, n.y - cur.y);
        if let Some(d) = dir {
            if d != step {
                turns += 1;
            }
        }
        dir = Some(step);
        prev = Some(cur);
        cur = n;
        visited += 1;
    }
    (visited == region.len()).then_some(turns)
}

/// How much of the lattice-surgery discipline validation enforces.
///
/// [`Structural`](Rigor::Structural) checks occupancy, corridor connectivity,
/// and slide collisions — properties any patch program must satisfy regardless
/// of its boundary conventions. [`Boundary`](Rigor::Boundary) additionally
/// enforces this crate's orientation semantics under the tracked per-qubit
/// [`Rotation`]s: a CNOT corridor must contact the control's Z boundary and the
/// target's X boundary, a T/S merge the target's Z boundary, and a cross-type
/// corridor must admit a twist-free boundary typing. Programs lifted from
/// external routers carry their own (unknown) orientation conventions and
/// replay at `Structural`; everything this compiler emits is held to
/// `Boundary`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Rigor {
    #[default]
    Structural,
    Boundary,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum LatticeStateError {
    #[error("lattice dimensions must be positive; got n={n}, m={m}")]
    NonPositiveDims { n: usize, m: usize },
    #[error("{0}")]
    Validation(String),
}

impl LatticeStateError {
    fn invalid(msg: impl Into<String>) -> Self {
        Self::Validation(msg.into())
    }
}

#[derive(Debug, Clone)]
pub struct LatticeState {
    n: usize,
    m: usize,
    rigor: Rigor,
    grid: Vec<Option<Occupant>>,
    placement: HashMap<LogicalQubit, PhysicalQubit>,
    rotation: HashMap<LogicalQubit, Rotation>,
    /// Fresh Bell-pair ids, assigned in `BellPrep` order.
    next_bell: u32,
    clock: Clock,
}

impl LatticeState {
    /// A state validating at [`Rigor::Structural`].
    pub fn new(n: usize, m: usize) -> Result<Self, LatticeStateError> {
        Self::with_rigor(n, m, Rigor::Structural)
    }

    /// A state validating at [`Rigor::Boundary`].
    pub fn strict(n: usize, m: usize) -> Result<Self, LatticeStateError> {
        Self::with_rigor(n, m, Rigor::Boundary)
    }

    pub fn with_rigor(n: usize, m: usize, rigor: Rigor) -> Result<Self, LatticeStateError> {
        Self::with_rigor_cult(n, m, rigor, 2.0)
    }

    /// Like [`Self::with_rigor`], but with the ASAP clock pricing
    /// `CultivateMagic` at `cult_rounds` logical timesteps (see
    /// [`crate::ir::physical::PhysicalOp::duration_with`]). Validation is
    /// duration-independent; only the replayed schedule shifts.
    pub fn with_rigor_cult(
        n: usize,
        m: usize,
        rigor: Rigor,
        cult_rounds: f64,
    ) -> Result<Self, LatticeStateError> {
        if n == 0 || m == 0 {
            return Err(LatticeStateError::NonPositiveDims { n, m });
        }
        Ok(Self {
            n,
            m,
            rigor,
            grid: vec![None; n * m],
            placement: HashMap::new(),
            rotation: HashMap::new(),
            next_bell: 0,
            clock: Clock::with_cult_rounds(cult_rounds),
        })
    }

    pub fn n(&self) -> usize {
        self.n
    }
    pub fn m(&self) -> usize {
        self.m
    }
    pub fn timespan(&self) -> f64 {
        self.clock.timespan()
    }

    pub fn free_time(&self, patch: PhysicalQubit) -> f64 {
        self.clock.free_time(patch)
    }

    /// Data qubit at `patch`, or `None` if empty / ancilla.
    pub fn qubit_at(&self, patch: PhysicalQubit) -> Option<LogicalQubit> {
        match self.get(patch) {
            Some(Occupant::Data(q)) => Some(q),
            _ => None,
        }
    }

    pub fn has_magic_at(&self, patch: PhysicalQubit) -> bool {
        matches!(self.get(patch), Some(Occupant::Magic))
    }

    pub fn has_y_at(&self, patch: PhysicalQubit) -> bool {
        matches!(self.get(patch), Some(Occupant::YState))
    }

    /// The pair id and boundary orientation of the Bell half at `patch`.
    pub fn bell_at(&self, patch: PhysicalQubit) -> Option<(u32, Rotation)> {
        match self.get(patch) {
            Some(Occupant::Bell(id, rot)) => Some((id, rot)),
            _ => None,
        }
    }

    pub fn is_empty(&self, patch: PhysicalQubit) -> bool {
        self.get(patch).is_none()
    }

    pub fn placement_of(&self, q: LogicalQubit) -> Option<PhysicalQubit> {
        self.placement.get(&q).copied()
    }

    pub fn rotation_of(&self, q: LogicalQubit) -> Option<Rotation> {
        self.rotation.get(&q).copied()
    }

    /// Validate `op`, then ASAP-schedule and mutate state.
    pub fn apply(&mut self, op: &PhysicalOp) -> Result<(), LatticeStateError> {
        self.check(op)?;
        self.clock.tick(op);
        self.mutate(op);
        Ok(())
    }

    // ----------------------------- internal helpers -----------------------------

    fn idx(&self, p: PhysicalQubit) -> Option<usize> {
        if p.x < 0 || p.y < 0 {
            return None;
        }
        let (x, y) = (p.x as usize, p.y as usize);
        if x >= self.n || y >= self.m {
            return None;
        }
        Some(x * self.m + y)
    }

    fn get(&self, p: PhysicalQubit) -> Option<Occupant> {
        self.idx(p).and_then(|i| self.grid[i])
    }

    fn set(&mut self, p: PhysicalQubit, occ: Option<Occupant>) {
        if let Some(i) = self.idx(p) {
            self.grid[i] = occ;
        }
    }

    fn in_bounds(&self, p: PhysicalQubit) -> bool {
        self.idx(p).is_some()
    }

    fn has_data(&self, p: PhysicalQubit) -> bool {
        matches!(self.get(p), Some(Occupant::Data(_)))
    }

    // ----------------------------- validation -----------------------------

    fn op_name(op: &PhysicalOp) -> &'static str {
        match op {
            PhysicalOp::Alloc { .. } => "Alloc",
            PhysicalOp::Free { .. } => "Free",
            PhysicalOp::H { .. } => "H",
            PhysicalOp::X { .. } => "X",
            PhysicalOp::Z { .. } => "Z",
            PhysicalOp::CultivateMagic { .. } => "CultivateMagic",
            PhysicalOp::PrepareY { .. } => "PrepareY",
            PhysicalOp::MeasureY { .. } => "MeasureY",
            PhysicalOp::Move { .. } => "Move",
            PhysicalOp::Rotate { .. } => "Rotate",
            PhysicalOp::Reconfigure { .. } => "Reconfigure",
            PhysicalOp::Cnot { .. } => "CNOT",
            PhysicalOp::BellPrep { .. } => "BellPrep",
            PhysicalOp::TeleCnot { .. } => "TeleCnot",
            PhysicalOp::T { .. } => "T",
            PhysicalOp::S { .. } => "S",
        }
    }

    fn check_bounds(&self, op: &PhysicalOp) -> Result<(), LatticeStateError> {
        let name = Self::op_name(op);
        for p in op.operands() {
            if !self.in_bounds(p) {
                return Err(LatticeStateError::invalid(format!(
                    "patch ({}, {}) out of bounds for {}x{} lattice (op={name})",
                    p.x, p.y, self.n, self.m
                )));
            }
        }
        Ok(())
    }

    fn require_data(&self, p: PhysicalQubit, role: &'static str) -> Result<(), LatticeStateError> {
        if !self.has_data(p) {
            return Err(LatticeStateError::invalid(format!(
                "expected a data qubit at {role}=({}, {}), found none",
                p.x, p.y
            )));
        }
        Ok(())
    }

    fn require_empty(&self, p: PhysicalQubit, role: &'static str) -> Result<(), LatticeStateError> {
        if self.get(p).is_some() {
            return Err(LatticeStateError::invalid(format!(
                "expected {role}=({}, {}) to be empty, but it is occupied",
                p.x, p.y
            )));
        }
        Ok(())
    }

    fn check_path_empty(&self, path: &BTreeSet<PhysicalQubit>) -> Result<(), LatticeStateError> {
        for p in path {
            self.require_empty(*p, "path patch")?;
        }
        Ok(())
    }

    fn check_corridor_connected(
        role: &'static str,
        anchors: &[PhysicalQubit],
        path: &BTreeSet<PhysicalQubit>,
    ) -> Result<(), LatticeStateError> {
        let mut cells: BTreeSet<PhysicalQubit> = path.iter().copied().collect();
        for a in anchors {
            cells.insert(*a);
        }
        if cells.len() <= 1 {
            return Ok(());
        }
        let start = anchors[0];
        let mut seen: BTreeSet<PhysicalQubit> = BTreeSet::new();
        seen.insert(start);
        let mut stack = vec![start];
        while let Some(p) = stack.pop() {
            for (dx, dy) in NEIGHBOR_OFFSETS {
                let n = PhysicalQubit::new(p.x + dx, p.y + dy);
                if cells.contains(&n) && !seen.contains(&n) {
                    seen.insert(n);
                    stack.push(n);
                }
            }
        }
        if seen != cells {
            return Err(LatticeStateError::invalid(format!(
                "{role} corridor not 4-connected"
            )));
        }
        Ok(())
    }

    /// Tracked rotation of the data qubit at `p` (callers check occupancy first).
    fn rotation_at(&self, p: PhysicalQubit) -> Rotation {
        self.qubit_at(p)
            .and_then(|q| self.rotation.get(&q).copied())
            .unwrap_or(Rotation::Xz)
    }

    /// Corridor cells contacting `patch` across `pair` — where the merge attaches.
    fn contacts<'a>(
        path: impl IntoIterator<Item = &'a PhysicalQubit>,
        patch: PhysicalQubit,
        pair: EdgePair,
    ) -> Vec<PhysicalQubit> {
        let flanks = pair.cells_of(patch);
        path.into_iter()
            .copied()
            .filter(|c| flanks.contains(c))
            .collect()
    }

    /// A CNOT corridor must contact the control's Z boundary and the target's X
    /// boundary (under the tracked rotations), and — since Z-against-X contacts
    /// carry unlike boundary types — the strip must admit a twist-free typing:
    /// the two contacts may not sit on one straight perimeter run. For a
    /// straight corridor that means some control/target contact pair must
    /// attach from different directions; any turned corridor has the corners a
    /// type change needs.
    fn check_cnot_boundaries(
        &self,
        control: PhysicalQubit,
        target: PhysicalQubit,
        path: &BTreeSet<PhysicalQubit>,
    ) -> Result<(), LatticeStateError> {
        let ctrl_contacts = Self::contacts(path, control, self.rotation_at(control).z_pair());
        if ctrl_contacts.is_empty() {
            return Err(LatticeStateError::invalid(format!(
                "cnot corridor does not contact the control's Z boundary at ({}, {})",
                control.x, control.y
            )));
        }
        let tgt_contacts = Self::contacts(path, target, self.rotation_at(target).x_pair());
        if tgt_contacts.is_empty() {
            return Err(LatticeStateError::invalid(format!(
                "cnot corridor does not contact the target's X boundary at ({}, {})",
                target.x, target.y
            )));
        }
        if collinear(path.iter().map(|p| (p.x, p.y))) {
            let dir = |c: PhysicalQubit, p: PhysicalQubit| (p.x - c.x, p.y - c.y);
            let ok = ctrl_contacts.iter().any(|&cc| {
                tgt_contacts
                    .iter()
                    .any(|&tc| dir(cc, control) != dir(tc, target))
            });
            if !ok {
                return Err(LatticeStateError::invalid(
                    "cnot corridor is a straight strip contacted from one side only; \
                     a Z-against-X merge needs a corner for the boundary type to change",
                ));
            }
        }
        Ok(())
    }

    /// An ancilla merge (T/S/Bell-half) must contact the operand on the edge
    /// pair its boundary lives on. The ancilla's own boundary typing is chosen
    /// at preparation, so like-type merges need no twist rule.
    fn check_face_contact(
        &self,
        role: &'static str,
        face: &'static str,
        patch: PhysicalQubit,
        pair: EdgePair,
        ancilla: PhysicalQubit,
        path: &BTreeSet<PhysicalQubit>,
    ) -> Result<(), LatticeStateError> {
        let region = path.iter().chain([&ancilla]);
        if Self::contacts(region, patch, pair).is_empty() {
            return Err(LatticeStateError::invalid(format!(
                "{role} merge does not contact the {face} boundary at ({}, {})",
                patch.x, patch.y
            )));
        }
        Ok(())
    }

    /// A T/S merge measures ZZ against its ancilla, so the merge region (path
    /// plus the ancilla patch itself) must contact the target's Z boundary.
    fn check_z_contact(
        &self,
        role: &'static str,
        target: PhysicalQubit,
        ancilla: PhysicalQubit,
        path: &BTreeSet<PhysicalQubit>,
    ) -> Result<(), LatticeStateError> {
        self.check_face_contact(
            role,
            "Z",
            target,
            self.rotation_at(target).z_pair(),
            ancilla,
            path,
        )
    }

    fn check(&self, op: &PhysicalOp) -> Result<(), LatticeStateError> {
        self.check_bounds(op)?;
        match op {
            PhysicalOp::Alloc { qubit, patch, .. } => {
                if qubit.0 >= u32::MAX - 1 {
                    return Err(LatticeStateError::invalid(format!(
                        "qubit id {} is reserved (sentinel range)",
                        qubit.0
                    )));
                }
                self.require_empty(*patch, "alloc patch")?;
                if let Some(prev) = self.placement.get(qubit) {
                    return Err(LatticeStateError::invalid(format!(
                        "qubit {:?} is already placed at ({}, {})",
                        qubit, prev.x, prev.y
                    )));
                }
            }
            PhysicalOp::Free { patch } => {
                match self.get(*patch) {
                    None => {
                        return Err(LatticeStateError::invalid(format!(
                            "cannot free empty patch ({}, {})",
                            patch.x, patch.y
                        )));
                    }
                    // Magic-family patches are released only by the op that
                    // measures them out, never by Free.
                    Some(Occupant::Magic | Occupant::MagicSpent) => {
                        return Err(LatticeStateError::invalid(format!(
                            "cannot free magic-state patch ({}, {}); it must be measured out",
                            patch.x, patch.y
                        )));
                    }
                    _ => {}
                }
            }
            PhysicalOp::H { patch } | PhysicalOp::X { patch } | PhysicalOp::Z { patch } => {
                self.require_data(*patch, "patch")?;
            }
            PhysicalOp::Move { source, dest, path } => {
                self.require_data(*source, "source")?;
                self.require_empty(*dest, "dest")?;
                self.check_path_empty(path)?;
                Self::check_corridor_connected("move", &[*source, *dest], path)?;
            }
            PhysicalOp::Rotate { patch, via } => {
                self.require_data(*patch, "patch")?;
                self.require_empty(*via, "via")?;
                if (patch.x - via.x).abs() + (patch.y - via.y).abs() != 1 {
                    return Err(LatticeStateError::invalid(format!(
                        "rotation cell ({}, {}) is not edge-adjacent to patch ({}, {})",
                        via.x, via.y, patch.x, patch.y
                    )));
                }
            }
            PhysicalOp::Reconfigure { moves } => {
                self.check_reconfigure(moves)?;
            }
            PhysicalOp::Cnot {
                control,
                target,
                path,
            } => {
                self.require_data(*control, "control")?;
                self.require_data(*target, "target")?;
                if path.is_empty() {
                    return Err(LatticeStateError::invalid(format!(
                        "cnot corridor needs at least one intermediate patch between control=({}, {}) and target=({}, {})",
                        control.x, control.y, target.x, target.y
                    )));
                }
                self.check_path_empty(path)?;
                Self::check_corridor_connected("cnot", &[*control, *target], path)?;
                if self.rigor == Rigor::Boundary {
                    self.check_cnot_boundaries(*control, *target, path)?;
                }
            }
            PhysicalOp::T {
                target,
                magic,
                path,
                ..
            } => {
                self.require_data(*target, "target")?;
                if !self.has_magic_at(*magic) {
                    return Err(LatticeStateError::invalid(format!(
                        "T expects a magic state at ({}, {}); none cultivated",
                        magic.x, magic.y
                    )));
                }
                self.check_path_empty(path)?;
                Self::check_corridor_connected("t", &[*target, *magic], path)?;
                if self.rigor == Rigor::Boundary {
                    self.check_z_contact("t", *target, *magic, path)?;
                }
            }
            PhysicalOp::S {
                target,
                y_patch,
                path,
                ..
            } => {
                self.require_data(*target, "target")?;
                if !self.has_y_at(*y_patch) {
                    return Err(LatticeStateError::invalid(format!(
                        "S expects a |Y> state at ({}, {}); none prepared",
                        y_patch.x, y_patch.y
                    )));
                }
                self.check_path_empty(path)?;
                Self::check_corridor_connected("s", &[*target, *y_patch], path)?;
                if self.rigor == Rigor::Boundary {
                    self.check_z_contact("s", *target, *y_patch, path)?;
                }
            }
            PhysicalOp::CultivateMagic { patch } | PhysicalOp::PrepareY { patch } => {
                self.require_empty(*patch, "cultivation patch")?;
            }
            PhysicalOp::BellPrep {
                a,
                b,
                path,
                rot_a,
                rot_b,
                kind,
            } => {
                self.require_empty(*a, "bell half")?;
                self.require_empty(*b, "bell half")?;
                self.check_path_empty(path)?;
                match kind {
                    BellKind::Split => {
                        let turns = strip_turns(*a, *b, path).ok_or_else(|| {
                            LatticeStateError::invalid(format!(
                                "bell split region from ({}, {}) to ({}, {}) is not a simple width-one strip",
                                a.x, a.y, b.x, b.y
                            ))
                        })?;
                        // Every corner of the strip turns the propagated
                        // boundary typing a quarter, so the end orientations
                        // differ exactly when it turns an odd number of times.
                        if (turns % 2 == 1) != (rot_a != rot_b) {
                            return Err(LatticeStateError::invalid(format!(
                                "bell split orientations disagree with the strip: {turns} turn(s) \
                                 cannot yield rot_a={rot_a:?}, rot_b={rot_b:?}"
                            )));
                        }
                    }
                    BellKind::MergeZz | BellKind::MergeXx => {
                        // The corridor measures a like-type joint operator, so
                        // its shape is unconstrained; it must be connected and
                        // contact each freshly initialized half on the boundary
                        // the measurement reads.
                        Self::check_corridor_connected("bell merge", &[*a, *b], path)?;
                        let pair_of = |rot: Rotation| match kind {
                            BellKind::MergeZz => rot.z_pair(),
                            _ => rot.x_pair(),
                        };
                        let face = if *kind == BellKind::MergeZz { "Z" } else { "X" };
                        self.check_face_contact("bell merge", face, *a, pair_of(*rot_a), *b, path)?;
                        self.check_face_contact("bell merge", face, *b, pair_of(*rot_b), *a, path)?;
                    }
                }
            }
            PhysicalOp::TeleCnot {
                control,
                ctrl_half,
                tgt_half,
                target,
                ctrl_path,
                tgt_path,
            } => {
                self.require_data(*control, "control")?;
                self.require_data(*target, "target")?;
                let (half_a, half_b) = (self.bell_at(*ctrl_half), self.bell_at(*tgt_half));
                let (rot_a, rot_b) = match (half_a, half_b) {
                    (Some((x, ra)), Some((y, rb))) if x == y => (ra, rb),
                    (Some(_), Some(_)) => {
                        return Err(LatticeStateError::invalid(
                            "teleported cnot consumes halves of two different Bell pairs",
                        ));
                    }
                    _ => {
                        return Err(LatticeStateError::invalid(format!(
                            "teleported cnot expects Bell halves at ({}, {}) and ({}, {})",
                            ctrl_half.x, ctrl_half.y, tgt_half.x, tgt_half.y
                        )));
                    }
                };
                self.check_path_empty(ctrl_path)?;
                self.check_path_empty(tgt_path)?;
                // The two merge regions act on different patches in the same
                // round, so they may not share a cell.
                let zz: BTreeSet<PhysicalQubit> =
                    ctrl_path.iter().copied().chain([*ctrl_half]).collect();
                let xx: BTreeSet<PhysicalQubit> =
                    tgt_path.iter().copied().chain([*tgt_half]).collect();
                if !zz.is_disjoint(&xx) {
                    return Err(LatticeStateError::invalid(
                        "teleported cnot's ZZ and XX merge regions overlap",
                    ));
                }
                Self::check_corridor_connected("tele-zz", &[*control, *ctrl_half], ctrl_path)?;
                Self::check_corridor_connected("tele-xx", &[*target, *tgt_half], tgt_path)?;
                if self.rigor == Rigor::Boundary {
                    self.check_face_contact(
                        "tele-zz",
                        "control's Z",
                        *control,
                        self.rotation_at(*control).z_pair(),
                        *ctrl_half,
                        ctrl_path,
                    )?;
                    self.check_face_contact(
                        "tele-xx",
                        "target's X",
                        *target,
                        self.rotation_at(*target).x_pair(),
                        *tgt_half,
                        tgt_path,
                    )?;
                    // The merges also meet the halves on the halves' own
                    // boundaries: ZZ on the control half's Z pair, XX on the
                    // target half's X pair, per the orientations fixed at prep.
                    self.check_face_contact(
                        "tele-zz",
                        "control half's Z",
                        *ctrl_half,
                        rot_a.z_pair(),
                        *control,
                        ctrl_path,
                    )?;
                    self.check_face_contact(
                        "tele-xx",
                        "target half's X",
                        *tgt_half,
                        rot_b.x_pair(),
                        *target,
                        tgt_path,
                    )?;
                }
            }
            PhysicalOp::MeasureY { patch } => {
                if !matches!(self.get(*patch), Some(Occupant::MagicSpent)) {
                    return Err(LatticeStateError::invalid(format!(
                        "MeasureY expects a consumed magic state at ({}, {}); none awaiting correction",
                        patch.x, patch.y
                    )));
                }
            }
        }
        Ok(())
    }

    fn check_reconfigure(
        &self,
        moves: &BTreeSet<(PhysicalQubit, Direction)>,
    ) -> Result<(), LatticeStateError> {
        if moves.is_empty() {
            return Err(LatticeStateError::invalid(
                "Reconfigure must move at least one patch",
            ));
        }
        let mut seen_src: BTreeSet<PhysicalQubit> = BTreeSet::new();
        for &(p, _) in moves {
            if !seen_src.insert(p) {
                return Err(LatticeStateError::invalid(format!(
                    "Reconfigure has conflicting moves for source ({}, {})",
                    p.x, p.y
                )));
            }
        }
        for &(p, _) in moves {
            match self.get(p) {
                None => {
                    return Err(LatticeStateError::invalid(format!(
                        "expected reconfigure source=({}, {}) to be occupied; found empty",
                        p.x, p.y
                    )));
                }
                // A magic patch in flight (fresh or awaiting its correction) is
                // pinned to its cell until measured out; relocating it would
                // strand the pending MeasureY.
                Some(Occupant::Magic | Occupant::MagicSpent) => {
                    return Err(LatticeStateError::invalid(format!(
                        "cannot reconfigure magic-state patch ({}, {})",
                        p.x, p.y
                    )));
                }
                _ => {}
            }
        }
        let mut dests: HashMap<PhysicalQubit, PhysicalQubit> = HashMap::new();
        for &(p, d) in moves {
            let (dx, dy) = d.offset();
            let dest = PhysicalQubit::new(p.x + dx, p.y + dy);
            if dests.values().any(|&v| v == dest) {
                return Err(LatticeStateError::invalid(
                    "two reconfigure moves share a destination",
                ));
            }
            dests.insert(p, dest);
        }
        let moving: BTreeSet<PhysicalQubit> = dests.keys().copied().collect();
        for (&src, &dest) in &dests {
            if !moving.contains(&dest) && self.get(dest).is_some() {
                return Err(LatticeStateError::invalid(format!(
                    "reconfigure move ({}, {}) -> ({}, {}) lands on a patch that does not move",
                    src.x, src.y, dest.x, dest.y
                )));
            }
        }
        let ordered: Vec<(PhysicalQubit, Direction)> = moves.iter().copied().collect();
        for i in 0..ordered.len() {
            let (p1, d1) = ordered[i];
            for &(p2, d2) in &ordered[i + 1..] {
                if moves_collide((p1.x, p1.y), d1.offset(), (p2.x, p2.y), d2.offset()) {
                    return Err(LatticeStateError::invalid(format!(
                        "reconfigure moves collide: ({}, {}) going {d1:?} and ({}, {}) going {d2:?}",
                        p1.x, p1.y, p2.x, p2.y
                    )));
                }
            }
        }
        for &(p, d) in &ordered {
            for dx in -1..=1 {
                for dy in -1..=1 {
                    let cell = PhysicalQubit::new(p.x + dx, p.y + dy);
                    if !moving.contains(&cell)
                        && self.get(cell).is_some()
                        && moves_collide((p.x, p.y), d.offset(), (cell.x, cell.y), (0, 0))
                    {
                        return Err(LatticeStateError::invalid(format!(
                            "reconfigure move ({}, {}) going {d:?} sweeps over the stationary patch at ({}, {})",
                            p.x, p.y, cell.x, cell.y
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    // ----------------------------- mutate -----------------------------

    fn mutate(&mut self, op: &PhysicalOp) {
        match op {
            PhysicalOp::Alloc {
                qubit,
                patch,
                rotation,
            } => {
                self.set(*patch, Some(Occupant::Data(*qubit)));
                self.placement.insert(*qubit, *patch);
                self.rotation.insert(*qubit, *rotation);
            }
            PhysicalOp::Free { patch } => {
                if let Some(Occupant::Data(q)) = self.get(*patch) {
                    self.placement.remove(&q);
                    self.rotation.remove(&q);
                }
                self.set(*patch, None);
            }
            PhysicalOp::H { patch } | PhysicalOp::Rotate { patch, .. } => {
                if let Some(Occupant::Data(q)) = self.get(*patch) {
                    if let Some(r) = self.rotation.get_mut(&q) {
                        *r = r.flip();
                    }
                }
            }
            PhysicalOp::Move { source, dest, .. } => {
                if let Some(Occupant::Data(q)) = self.get(*source) {
                    self.set(*source, None);
                    self.set(*dest, Some(Occupant::Data(q)));
                    self.placement.insert(q, *dest);
                }
            }
            PhysicalOp::Reconfigure { moves } => {
                // Two-phase swap: pop all sources first, then place at dests.
                let relocated: Vec<(Occupant, PhysicalQubit)> = moves
                    .iter()
                    .map(|&(src, d)| {
                        let (dx, dy) = d.offset();
                        let dest = PhysicalQubit::new(src.x + dx, src.y + dy);
                        let occ = self.get(src).expect("validated");
                        self.set(src, None);
                        (occ, dest)
                    })
                    .collect();
                for (occ, dest) in relocated {
                    self.set(dest, Some(occ));
                    if let Occupant::Data(q) = occ {
                        self.placement.insert(q, dest);
                    }
                }
            }
            PhysicalOp::CultivateMagic { patch } => {
                self.set(*patch, Some(Occupant::Magic));
            }
            PhysicalOp::BellPrep {
                a, b, rot_a, rot_b, ..
            } => {
                let id = self.next_bell;
                self.next_bell += 1;
                self.set(*a, Some(Occupant::Bell(id, *rot_a)));
                self.set(*b, Some(Occupant::Bell(id, *rot_b)));
            }
            PhysicalOp::TeleCnot {
                ctrl_half,
                tgt_half,
                ..
            } => {
                self.set(*ctrl_half, None);
                self.set(*tgt_half, None);
            }
            PhysicalOp::PrepareY { patch } => {
                self.set(*patch, Some(Occupant::YState));
            }
            PhysicalOp::T { magic, .. } => {
                // The merge consumes the magic but leaves the patch occupied
                // until its Y-basis correction (`MeasureY`) measures it out.
                self.set(*magic, Some(Occupant::MagicSpent));
            }
            PhysicalOp::MeasureY { patch } => {
                self.set(*patch, None);
            }
            PhysicalOp::S { y_patch, .. } => {
                self.set(*y_patch, None);
            }
            PhysicalOp::X { .. } | PhysicalOp::Z { .. } | PhysicalOp::Cnot { .. } => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::physical::{Direction, PhysicalOp, Rotation};
    use std::collections::BTreeSet;

    fn pq(x: i32, y: i32) -> PhysicalQubit {
        PhysicalQubit::new(x, y)
    }

    #[test]
    fn alloc_places_qubit() {
        let mut s = LatticeState::new(4, 4).unwrap();
        s.apply(&PhysicalOp::Alloc {
            qubit: LogicalQubit(0),
            patch: pq(1, 2),
            rotation: Rotation::Xz,
        })
        .unwrap();
        assert_eq!(s.qubit_at(pq(1, 2)), Some(LogicalQubit(0)));
        assert_eq!(s.placement_of(LogicalQubit(0)), Some(pq(1, 2)));
        assert_eq!(s.rotation_of(LogicalQubit(0)), Some(Rotation::Xz));
    }

    #[test]
    fn alloc_oob_rejected() {
        let mut s = LatticeState::new(4, 4).unwrap();
        let err = s
            .apply(&PhysicalOp::Alloc {
                qubit: LogicalQubit(0),
                patch: pq(4, 0),
                rotation: Rotation::Xz,
            })
            .unwrap_err();
        assert!(matches!(err, LatticeStateError::Validation(_)));
    }

    #[test]
    fn alloc_into_occupied_rejected() {
        let mut s = LatticeState::new(4, 4).unwrap();
        s.apply(&PhysicalOp::Alloc {
            qubit: LogicalQubit(0),
            patch: pq(1, 2),
            rotation: Rotation::Xz,
        })
        .unwrap();
        let err = s
            .apply(&PhysicalOp::Alloc {
                qubit: LogicalQubit(1),
                patch: pq(1, 2),
                rotation: Rotation::Xz,
            })
            .unwrap_err();
        assert!(matches!(err, LatticeStateError::Validation(_)));
    }

    #[test]
    fn double_alloc_same_qubit_rejected() {
        let mut s = LatticeState::new(4, 4).unwrap();
        s.apply(&PhysicalOp::Alloc {
            qubit: LogicalQubit(0),
            patch: pq(0, 0),
            rotation: Rotation::Xz,
        })
        .unwrap();
        let err = s
            .apply(&PhysicalOp::Alloc {
                qubit: LogicalQubit(0),
                patch: pq(0, 1),
                rotation: Rotation::Xz,
            })
            .unwrap_err();
        assert!(matches!(err, LatticeStateError::Validation(_)));
    }

    #[test]
    fn h_flips_rotation() {
        let mut s = LatticeState::new(3, 3).unwrap();
        s.apply(&PhysicalOp::Alloc {
            qubit: LogicalQubit(0),
            patch: pq(0, 0),
            rotation: Rotation::Xz,
        })
        .unwrap();
        s.apply(&PhysicalOp::H { patch: pq(0, 0) }).unwrap();
        assert_eq!(s.rotation_of(LogicalQubit(0)), Some(Rotation::Zx));
    }

    /// Cultivate + T + MeasureY through one magic patch, exercising the full
    /// `empty -> Magic -> MagicSpent -> empty` lifecycle.
    fn cultivate_t_into_spent(s: &mut LatticeState) {
        s.apply(&PhysicalOp::Alloc {
            qubit: LogicalQubit(0),
            patch: pq(0, 0),
            rotation: Rotation::Xz,
        })
        .unwrap();
        s.apply(&PhysicalOp::CultivateMagic { patch: pq(2, 0) })
            .unwrap();
        assert!(s.has_magic_at(pq(2, 0)));
        let mut path = BTreeSet::new();
        path.insert(pq(1, 0));
        s.apply(&PhysicalOp::T {
            target: pq(0, 0),
            magic: pq(2, 0),
            path,
            adjoint: false,
        })
        .unwrap();
    }

    #[test]
    fn cultivate_t_then_measure_y() {
        let mut s = LatticeState::new(4, 4).unwrap();
        cultivate_t_into_spent(&mut s);
        // The merge consumes the magic but the patch stays occupied (spent) until
        // its Y-basis correction: not empty, and not re-consumable as fresh magic.
        assert!(!s.is_empty(pq(2, 0)));
        assert!(!s.has_magic_at(pq(2, 0)));
        s.apply(&PhysicalOp::MeasureY { patch: pq(2, 0) }).unwrap();
        assert!(s.is_empty(pq(2, 0)));
    }

    #[test]
    fn measure_y_requires_consumed_magic() {
        let mut s = LatticeState::new(4, 4).unwrap();
        // No T has run, so there is nothing awaiting correction.
        assert!(s.apply(&PhysicalOp::MeasureY { patch: pq(2, 0) }).is_err());
        s.apply(&PhysicalOp::CultivateMagic { patch: pq(2, 0) })
            .unwrap();
        // Fresh (un-consumed) magic is not a valid MeasureY target either.
        assert!(s.apply(&PhysicalOp::MeasureY { patch: pq(2, 0) }).is_err());
    }

    #[test]
    fn spent_magic_cannot_be_freed_or_moved_before_measure_y() {
        let mut s = LatticeState::new(4, 4).unwrap();
        cultivate_t_into_spent(&mut s);
        // Free and Reconfigure must refuse a spent magic patch; only MeasureY
        // may release it.
        assert!(s.apply(&PhysicalOp::Free { patch: pq(2, 0) }).is_err());
        let mut moves = BTreeSet::new();
        moves.insert((pq(2, 0), Direction::N));
        assert!(s.apply(&PhysicalOp::Reconfigure { moves }).is_err());
        assert!(!s.is_empty(pq(2, 0)));
    }

    fn path_of(cells: &[(i32, i32)]) -> BTreeSet<PhysicalQubit> {
        cells.iter().map(|&(x, y)| pq(x, y)).collect()
    }

    fn alloc_pair(s: &mut LatticeState) {
        for (q, (x, y)) in [(LogicalQubit(0), (0, 0)), (LogicalQubit(1), (3, 0))] {
            s.apply(&PhysicalOp::Alloc {
                qubit: q,
                patch: pq(x, y),
                rotation: Rotation::Xz,
            })
            .unwrap();
        }
    }

    /// Equal rotations put the control's Z boundary (N/S) against the target's
    /// X boundary (W/E): a corridor hugging the wrong faces is rejected, one on
    /// the right faces passes.
    #[test]
    fn cnot_boundary_faces_are_enforced() {
        let mut s = LatticeState::strict(5, 5).unwrap();
        alloc_pair(&mut s);
        // In-line corridor touches control on its E face (an X side): rejected.
        let err = s
            .apply(&PhysicalOp::Cnot {
                control: pq(0, 0),
                target: pq(3, 0),
                path: path_of(&[(1, 0), (2, 0)]),
            })
            .unwrap_err();
        assert!(err.to_string().contains("Z boundary"));

        // Over the top: control's N face (Z) to the target's W face (X).
        s.apply(&PhysicalOp::Cnot {
            control: pq(0, 0),
            target: pq(3, 0),
            path: path_of(&[(0, 1), (1, 1), (2, 1), (2, 0)]),
        })
        .unwrap();
    }

    /// A swapped-role corridor (control X face, target Z face) is exactly the
    /// CNOT(target -> control) realization; the strict state refuses it.
    #[test]
    fn cnot_swapped_faces_rejected() {
        let mut s = LatticeState::strict(5, 5).unwrap();
        alloc_pair(&mut s);
        // Touches control only on its E face (X) and target only on its N face (Z).
        let err = s
            .apply(&PhysicalOp::Cnot {
                control: pq(0, 0),
                target: pq(3, 0),
                path: path_of(&[(1, 0), (1, 1), (2, 1), (3, 1)]),
            })
            .unwrap_err();
        assert!(matches!(err, LatticeStateError::Validation(_)));
    }

    /// Differing rotations put both required boundaries on the same edge-pair
    /// orientation. A straight strip contacted from one side only has no corner
    /// for the Z-to-X type change and is rejected; contacting the two patches
    /// from different directions (here: in line, across the strip's ends) is
    /// twist-free and passes.
    #[test]
    fn cnot_differing_rotations_straight_strip_needs_different_contact_dirs() {
        let mut s = LatticeState::strict(5, 5).unwrap();
        alloc_pair(&mut s);
        // H on the target: its X boundary moves to N/S, like the control's Z.
        s.apply(&PhysicalOp::H { patch: pq(3, 0) }).unwrap();
        let err = s
            .apply(&PhysicalOp::Cnot {
                control: pq(0, 0),
                target: pq(3, 0),
                path: path_of(&[(0, 1), (1, 1), (2, 1), (3, 1)]),
            })
            .unwrap_err();
        assert!(err.to_string().contains("straight strip"));

        // H on the control too: Z moves to W/E, target X on N/S — stepped
        // corridor from the control's E face to the target's N face.
        s.apply(&PhysicalOp::H { patch: pq(0, 0) }).unwrap();
        s.apply(&PhysicalOp::Cnot {
            control: pq(0, 0),
            target: pq(3, 0),
            path: path_of(&[(1, 0), (1, 1), (2, 1), (3, 1)]),
        })
        .unwrap();
    }

    /// Structural rigor skips the boundary discipline: a foreign program's
    /// corridor is accepted wherever it attaches.
    #[test]
    fn structural_rigor_accepts_any_faces() {
        let mut s = LatticeState::new(5, 5).unwrap();
        alloc_pair(&mut s);
        s.apply(&PhysicalOp::Cnot {
            control: pq(0, 0),
            target: pq(3, 0),
            path: path_of(&[(1, 0), (2, 0)]),
        })
        .unwrap();
    }

    #[test]
    fn rotate_flips_rotation_and_needs_adjacent_free_cell() {
        let mut s = LatticeState::strict(4, 4).unwrap();
        s.apply(&PhysicalOp::Alloc {
            qubit: LogicalQubit(0),
            patch: pq(1, 1),
            rotation: Rotation::Xz,
        })
        .unwrap();
        // Non-adjacent via cell rejected.
        assert!(s
            .apply(&PhysicalOp::Rotate {
                patch: pq(1, 1),
                via: pq(3, 1)
            })
            .is_err());
        s.apply(&PhysicalOp::Rotate {
            patch: pq(1, 1),
            via: pq(2, 1),
        })
        .unwrap();
        assert_eq!(s.rotation_of(LogicalQubit(0)), Some(Rotation::Zx));
        // The via cell is only borrowed; it stays empty.
        assert!(s.is_empty(pq(2, 1)));
    }

    /// The T merge must reach the target's Z boundary under strict rigor.
    #[test]
    fn t_merge_must_contact_z_boundary() {
        let mut s = LatticeState::strict(4, 4).unwrap();
        s.apply(&PhysicalOp::Alloc {
            qubit: LogicalQubit(0),
            patch: pq(0, 0),
            rotation: Rotation::Xz,
        })
        .unwrap();
        s.apply(&PhysicalOp::CultivateMagic { patch: pq(2, 0) })
            .unwrap();
        // Magic sits on the target's E face (X side for Xz): rejected.
        let mut path = BTreeSet::new();
        path.insert(pq(1, 0));
        let err = s
            .apply(&PhysicalOp::T {
                target: pq(0, 0),
                magic: pq(2, 0),
                path,
                adjoint: false,
            })
            .unwrap_err();
        assert!(err.to_string().contains("Z boundary"));

        // Route around to the target's N face (Z side): accepted.
        let path = path_of(&[(1, 0), (1, 1), (0, 1)]);
        s.apply(&PhysicalOp::T {
            target: pq(0, 0),
            magic: pq(2, 0),
            path,
            adjoint: false,
        })
        .unwrap();
    }

    #[test]
    fn asap_schedule_two_qubit_dep() {
        let mut s = LatticeState::new(4, 1).unwrap();
        for q in 0..2u32 {
            s.apply(&PhysicalOp::Alloc {
                qubit: LogicalQubit(q),
                patch: pq(q as i32, 0),
                rotation: Rotation::Xz,
            })
            .unwrap();
        }
        s.apply(&PhysicalOp::CultivateMagic { patch: pq(3, 0) })
            .unwrap();
        let mut path = BTreeSet::new();
        path.insert(pq(2, 0));
        s.apply(&PhysicalOp::T {
            target: pq(1, 0),
            magic: pq(3, 0),
            path,
            adjoint: false,
        })
        .unwrap();
        // Cultivate (2.0) on patch (3,0) must finish before T starts; T adds 1.0.
        assert_eq!(s.timespan(), 3.0);
    }

    #[test]
    fn reconfigure_swap_collides() {
        let mut s = LatticeState::new(3, 3).unwrap();
        s.apply(&PhysicalOp::Alloc {
            qubit: LogicalQubit(0),
            patch: pq(0, 0),
            rotation: Rotation::Xz,
        })
        .unwrap();
        s.apply(&PhysicalOp::Alloc {
            qubit: LogicalQubit(1),
            patch: pq(1, 0),
            rotation: Rotation::Xz,
        })
        .unwrap();
        let mut moves = BTreeSet::new();
        moves.insert((pq(0, 0), Direction::E));
        moves.insert((pq(1, 0), Direction::W));
        let err = s.apply(&PhysicalOp::Reconfigure { moves }).unwrap_err();
        assert!(matches!(err, LatticeStateError::Validation(_)));
    }

    #[test]
    fn reconfigure_relocates_placement() {
        let mut s = LatticeState::new(3, 3).unwrap();
        s.apply(&PhysicalOp::Alloc {
            qubit: LogicalQubit(0),
            patch: pq(0, 0),
            rotation: Rotation::Xz,
        })
        .unwrap();
        let mut moves = BTreeSet::new();
        moves.insert((pq(0, 0), Direction::E));
        s.apply(&PhysicalOp::Reconfigure { moves }).unwrap();
        assert!(s.is_empty(pq(0, 0)));
        assert_eq!(s.qubit_at(pq(1, 0)), Some(LogicalQubit(0)));
        assert_eq!(s.placement_of(LogicalQubit(0)), Some(pq(1, 0)));
    }

    fn bell(
        a: (i32, i32),
        b: (i32, i32),
        path: &[(i32, i32)],
        ra: Rotation,
        rb: Rotation,
    ) -> PhysicalOp {
        PhysicalOp::BellPrep {
            a: pq(a.0, a.1),
            b: pq(b.0, b.1),
            path: path_of(path),
            rot_a: ra,
            rot_b: rb,
            kind: BellKind::Split,
        }
    }

    /// Merge preps free the orientations but pin the corridor's contact faces.
    #[test]
    fn bell_merge_prep_checks_contact_faces() {
        let mut s = LatticeState::strict(4, 4).unwrap();
        // ZZ merge, both halves Xz (Z on N/S): a vertical corridor between
        // vertically separated halves contacts both Z faces.
        s.apply(&PhysicalOp::BellPrep {
            a: pq(0, 0),
            b: pq(0, 2),
            path: path_of(&[(0, 1)]),
            rot_a: Rotation::Xz,
            rot_b: Rotation::Xz,
            kind: BellKind::MergeZz,
        })
        .unwrap();
        // Same geometry with Zx halves (Z on W/E): the corridor arrives on the
        // wrong faces.
        assert!(s
            .apply(&PhysicalOp::BellPrep {
                a: pq(2, 0),
                b: pq(2, 2),
                path: path_of(&[(2, 1)]),
                rot_a: Rotation::Zx,
                rot_b: Rotation::Zx,
                kind: BellKind::MergeZz,
            })
            .is_err());
        // ...but an XX merge reads exactly those faces.
        s.apply(&PhysicalOp::BellPrep {
            a: pq(2, 0),
            b: pq(2, 2),
            path: path_of(&[(2, 1)]),
            rot_a: Rotation::Zx,
            rot_b: Rotation::Zx,
            kind: BellKind::MergeXx,
        })
        .unwrap();
        // Merge preps allow differing orientations: the corridor bends from
        // one half's N/S Z-face to the other's W/E Z-face.
        let mut s2 = LatticeState::strict(4, 4).unwrap();
        s2.apply(&PhysicalOp::BellPrep {
            a: pq(0, 0),
            b: pq(2, 1),
            path: path_of(&[(0, 1), (1, 1)]),
            rot_a: Rotation::Xz,
            rot_b: Rotation::Zx,
            kind: BellKind::MergeZz,
        })
        .unwrap();
    }

    #[test]
    fn bell_prep_strip_must_be_simple_and_parity_consistent() {
        let mut s = LatticeState::strict(4, 4).unwrap();
        // Disconnected ends are not a strip.
        assert!(s
            .apply(&bell((0, 0), (2, 0), &[], Rotation::Xz, Rotation::Xz))
            .is_err());
        // A straight strip keeps the orientation: differing rotations rejected.
        assert!(s
            .apply(&bell((0, 0), (2, 0), &[(1, 0)], Rotation::Xz, Rotation::Zx))
            .is_err());
        s.apply(&bell((0, 0), (2, 0), &[(1, 0)], Rotation::Xz, Rotation::Xz))
            .unwrap();
        assert_eq!(
            s.bell_at(pq(0, 0)).unwrap().0,
            s.bell_at(pq(2, 0)).unwrap().0
        );
        // The interior was only borrowed for the split round.
        assert!(s.is_empty(pq(1, 0)));
        // One turn flips the far half's orientation: equal rotations rejected.
        assert!(s
            .apply(&bell((0, 1), (1, 2), &[(0, 2)], Rotation::Xz, Rotation::Xz))
            .is_err());
        s.apply(&bell((0, 1), (1, 2), &[(0, 2)], Rotation::Xz, Rotation::Zx))
            .unwrap();
        // Occupied cells refuse another prep.
        assert!(s
            .apply(&bell((0, 0), (0, 1), &[], Rotation::Xz, Rotation::Xz))
            .is_err());
    }

    #[test]
    fn tele_cnot_enforces_pair_discipline_and_faces() {
        let mut s = LatticeState::strict(5, 5).unwrap();
        alloc_pair(&mut s); // control (0,0), target (3,0), both Xz
                            // Two separate pairs: consuming one half of each is rejected.
        s.apply(&bell((0, 1), (1, 1), &[], Rotation::Xz, Rotation::Xz))
            .unwrap();
        s.apply(&bell((3, 2), (4, 2), &[], Rotation::Xz, Rotation::Xz))
            .unwrap();
        let err = s
            .apply(&PhysicalOp::TeleCnot {
                control: pq(0, 0),
                ctrl_half: pq(0, 1),
                tgt_half: pq(3, 2),
                target: pq(3, 0),
                ctrl_path: BTreeSet::new(),
                tgt_path: BTreeSet::new(),
            })
            .unwrap_err();
        assert!(err.to_string().contains("different Bell pairs"));
        // Same pair, correct faces: ctrl_half on the control's N face (Z pair),
        // tgt_half chain reaching the target's W face (X pair).
        s.apply(&PhysicalOp::TeleCnot {
            control: pq(0, 0),
            ctrl_half: pq(0, 1),
            tgt_half: pq(1, 1),
            target: pq(3, 0),
            ctrl_path: BTreeSet::new(),
            tgt_path: path_of(&[(2, 1), (2, 0)]),
        })
        .unwrap();
        // Both halves are measured out.
        assert!(s.is_empty(pq(0, 1)));
        assert!(s.is_empty(pq(1, 1)));
        // The second pair is untouched and still consumable exactly once.
        assert_eq!(
            s.bell_at(pq(3, 2)).unwrap().0,
            s.bell_at(pq(4, 2)).unwrap().0
        );
    }

    #[test]
    fn tele_cnot_rejects_overlapping_merge_regions() {
        let mut s = LatticeState::strict(5, 5).unwrap();
        alloc_pair(&mut s);
        s.apply(&bell((0, 1), (1, 1), &[], Rotation::Xz, Rotation::Xz))
            .unwrap();
        let err = s
            .apply(&PhysicalOp::TeleCnot {
                control: pq(0, 0),
                ctrl_half: pq(0, 1),
                tgt_half: pq(1, 1),
                target: pq(3, 0),
                ctrl_path: path_of(&[(2, 1)]),
                tgt_path: path_of(&[(2, 1), (2, 0)]),
            })
            .unwrap_err();
        assert!(err.to_string().contains("overlap"));
    }
}
