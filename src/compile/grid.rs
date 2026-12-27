//! The slide configuration's state: a relocatable virtual-to-physical embedding.
//!
//! [`SlideGrid`] owns the slot positions, free corridor cells, and per-slot
//! rotations of the current two-array configuration. It answers in-place
//! routing queries ([`route_merge`](SlideGrid::route_merge),
//! [`ancilla_sites`](SlideGrid::ancilla_sites)) and commits a reshape
//! ([`apply_config`](SlideGrid::apply_config)). Solving a *new* configuration
//! and planning the moves to reach it is the reconfigurer's job, not the grid's.

use std::collections::{HashMap, HashSet, VecDeque};

use rustc_hash::FxHashSet;

use crate::compile::geometry::{
    free_cells, initial_arrays, mirror_cell, mirror_qubit, positions, side_cell, sides_of, x_pair,
    z_pair, Cell, Frame, Side, Slot,
};
use crate::ir::logical::LogicalQubit;
use crate::ir::physical::{collinear, BellKind, Rotation};
use crate::twoarray::Completion;

/// The current two-array configuration as a slot→cell embedding plus the free
/// corridor and per-slot rotations.
#[derive(Debug, Clone)]
pub struct SlideGrid {
    n: u32,
    m: u32,
    rotations: HashMap<Slot, Rotation>,
    positions: HashMap<Slot, Cell>,
    free: HashSet<Cell>,
    /// The two-array completion the embedding was solved from, and whether it
    /// is expressed in the column-mirrored frame. The reconfigurer seeds the
    /// next solve from it, so consecutive configurations drift as little as
    /// possible.
    completion: Completion,
    mirrored: bool,
    /// Slot each data qubit is bound to (qubit→slot). Slots no qubit binds carry
    /// no patch, so their cells are free routing/cultivation space (the density
    /// slack at `k > 1`).
    binding: HashMap<LogicalQubit, Slot>,
    /// The bound slots — `binding`'s values, kept as a set for membership tests.
    bound: HashSet<Slot>,
    /// Cache of [`routing_free`](Self::routing_free): the corridor plus every
    /// unbound slot's cell, or the corridor alone under [`corridor_only`].
    /// Maintained incrementally on `bind` and rebuilt on re-embedding, so
    /// routing queries never materialize it per call.
    routing: HashSet<Cell>,
    /// Dense mirror of `routing` over rows/cols -1..=n+1/-1..=m+1 (the corridor
    /// grid plus a one-cell border that side-stepping can reach), for O(1)
    /// membership without hashing. `bits_stride` is the row stride.
    bits: Vec<bool>,
    bits_stride: i32,
    /// Dense mirrors of `positions` and `rotations` (slot index `row*m + col`),
    /// so the per-gate lookups never hash.
    pos_vec: Vec<Cell>,
    rot_vec: Vec<Rotation>,
}

/// Membership view over the routable cells minus a per-tick reservation —
/// what every routing query consults, without building a set per call.
struct Freeness<'a> {
    grid: &'a SlideGrid,
    reserved: &'a FxHashSet<Cell>,
}

impl Freeness<'_> {
    #[inline]
    fn has(&self, c: Cell) -> bool {
        self.grid.routing_bit(c) && !self.reserved.contains(&c)
    }
}

/// Generation-stamped BFS scratch, one per thread: visited marks survive
/// across calls without clearing (a mark is valid only when its stamp equals
/// the current epoch), so the per-query searches allocate nothing. `parent`
/// entries are dense indices (`u32::MAX` = search root). The strip arrays are
/// 4x larger — one lane per (last-step axis, turn parity) state.
struct BfsScratch {
    epoch: u32,
    cells: usize,
    stamp: Vec<u32>,
    parent: Vec<u32>,
    strip_stamp: Vec<u32>,
    strip_parent: Vec<u32>,
    queue: VecDeque<u32>,
}

impl BfsScratch {
    fn begin(&mut self, cells: usize) {
        if self.cells < cells {
            self.cells = cells;
            self.stamp = vec![0; cells];
            self.parent = vec![0; cells];
            self.strip_stamp = vec![0; cells * 4];
            self.strip_parent = vec![0; cells * 4];
            self.epoch = 0;
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamp.fill(0);
            self.strip_stamp.fill(0);
            self.epoch = 1;
        }
        self.queue.clear();
    }
}

/// Report whether routing is restricted to the corridor.
///
/// Normally the cell of every slot that binds no qubit is routing space: CNOT
/// paths, Bell pairs, and magic and |Y⟩ states may use it. Setting
/// `RUSHHOUR_CORRIDOR_ONLY` makes those cells dead space, so the compiler
/// works within the fixed corridor alone, as a design that reserves its routing
/// before execution would. This is the ablation switch that measures what
/// on-demand use of spare tiles buys. The variable is read once per process.
fn corridor_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("RUSHHOUR_CORRIDOR_ONLY").is_ok())
}

thread_local! {
    static BFS_SCRATCH: std::cell::RefCell<BfsScratch> =
        const { std::cell::RefCell::new(BfsScratch {
            epoch: 0,
            cells: 0,
            stamp: Vec::new(),
            parent: Vec::new(),
            strip_stamp: Vec::new(),
            strip_parent: Vec::new(),
            queue: VecDeque::new(),
        }) };
}

impl SlideGrid {
    /// Start in the all-NW configuration (every qubit at its NW quadrant).
    pub fn new_nw(n: u32, m: u32) -> Self {
        let comp = initial_arrays(n as i32, m as i32);
        let positions = positions(&comp.a, &comp.b);
        let free = free_cells(&positions, n as i32, m as i32);
        let rotations = positions.keys().map(|&q| (q, Rotation::Xz)).collect();
        let mut grid = Self {
            n,
            m,
            rotations,
            positions,
            free,
            completion: comp,
            mirrored: false,
            binding: HashMap::new(),
            bound: HashSet::new(),
            routing: HashSet::new(),
            bits: Vec::new(),
            bits_stride: m as i32 + 3,
            pos_vec: Vec::new(),
            rot_vec: vec![Rotation::Xz; (n * m) as usize],
        };
        grid.rebuild_routing();
        grid
    }

    #[inline]
    fn slot_idx(&self, s: Slot) -> usize {
        (s.row * self.m as i32 + s.col) as usize
    }

    /// Dense index of `cell` in `bits`, or `None` outside the bordered grid.
    #[inline]
    fn bit_idx(&self, c: Cell) -> Option<usize> {
        let (r, k) = (c.row + 1, c.col + 1);
        if r < 0 || k < 0 || r > self.n as i32 + 2 || k >= self.bits_stride {
            return None;
        }
        Some((r * self.bits_stride + k) as usize)
    }

    /// O(1) routing-free membership (bordered-grid cells only).
    #[inline]
    fn routing_bit(&self, c: Cell) -> bool {
        self.bit_idx(c).is_some_and(|i| self.bits[i])
    }

    /// Bind a data qubit to a slot.
    pub fn bind(&mut self, qubit: LogicalQubit, slot: Slot) {
        self.binding.insert(qubit, slot);
        if self.bound.insert(slot) {
            let cell = self.positions[&slot];
            self.routing.remove(&cell);
            if let Some(i) = self.bit_idx(cell) {
                self.bits[i] = false;
            }
        }
    }

    /// Recompute the routing-free cache from `free`, `positions`, and `bound`.
    fn rebuild_routing(&mut self) {
        self.routing = self.free.clone();
        if !corridor_only() {
            for (slot, &cell) in &self.positions {
                if !self.bound.contains(slot) {
                    self.routing.insert(cell);
                }
            }
        }
        self.bits = vec![false; ((self.n as i32 + 3) * self.bits_stride) as usize];
        let cells: Vec<Cell> = self.routing.iter().copied().collect();
        for c in cells {
            if let Some(i) = self.bit_idx(c) {
                self.bits[i] = true;
            }
        }
        self.pos_vec = vec![Cell::new(0, 0); (self.n * self.m) as usize];
        for (&slot, &cell) in &self.positions {
            let i = (slot.row * self.m as i32 + slot.col) as usize;
            self.pos_vec[i] = cell;
        }
        for (&slot, &rot) in &self.rotations {
            let i = (slot.row * self.m as i32 + slot.col) as usize;
            self.rot_vec[i] = rot;
        }
    }

    /// The slot a qubit is bound to.
    pub fn slot_of(&self, qubit: LogicalQubit) -> Slot {
        self.binding[&qubit]
    }

    pub fn n(&self) -> u32 {
        self.n
    }
    pub fn m(&self) -> u32 {
        self.m
    }
    /// The cell↔patch coordinate frame for this grid (flips on the row count).
    pub fn frame(&self) -> Frame {
        Frame::new(self.n as i32)
    }
    /// The physical cell a slot currently maps to.
    pub fn cell_of(&self, slot: Slot) -> Cell {
        self.pos_vec[self.slot_idx(slot)]
    }
    /// The corridor cells (unoccupied cells of the `(n+1)×(m+1)` grid).
    pub fn free(&self) -> &HashSet<Cell> {
        &self.free
    }
    pub fn rotation_of(&self, q: Slot) -> Rotation {
        self.rot_vec[self.slot_idx(q)]
    }
    pub fn flip_rotation(&mut self, q: Slot) {
        let i = self.slot_idx(q);
        self.rot_vec[i] = self.rot_vec[i].flip();
        if let Some(r) = self.rotations.get_mut(&q) {
            *r = r.flip();
        }
    }

    /// Cells free to route or cultivate through: the corridor plus every unbound
    /// slot's cell (unbound slots have no patch, so their cells are free space).
    pub fn routing_free(&self) -> &HashSet<Cell> {
        &self.routing
    }

    /// Cells of the bound (patch-carrying) slots — what the move planner
    /// relocates on a reshape; unbound slots slide in the bookkeeping alone.
    pub fn real_positions(&self) -> HashMap<Slot, Cell> {
        self.positions
            .iter()
            .filter(|(slot, _)| self.bound.contains(slot))
            .map(|(&s, &c)| (s, c))
            .collect()
    }

    /// The completion the current embedding was solved from, and whether it is
    /// expressed in the column-mirrored frame.
    pub fn completion(&self) -> (&Completion, bool) {
        (&self.completion, self.mirrored)
    }

    /// Commit a reshape: re-embed on a solved `completion` (un-mirroring the
    /// positions when it was solved in the mirrored frame).
    pub fn apply_config(&mut self, completion: Completion, mirrored: bool) {
        let (n, m) = (self.n as i32, self.m as i32);
        let pos = positions(&completion.a, &completion.b);
        let free = free_cells(&pos, n, m);
        if mirrored {
            self.positions = pos
                .into_iter()
                .map(|(q, c)| (mirror_qubit(q, m), mirror_cell(c, m)))
                .collect();
            self.free = free.into_iter().map(|c| mirror_cell(c, m)).collect();
        } else {
            self.positions = pos;
            self.free = free;
        }
        self.completion = completion;
        self.mirrored = mirrored;
        self.rebuild_routing();
    }

    /// Route a CNOT merge from control `a` to target `b` under the *current*
    /// config, without reshaping, avoiding the `reserved` cells already taken by
    /// other merges this tick. Routing around them lets several merges run
    /// concurrently through disjoint paths in the free space. `None` if no free
    /// path reaches both.
    ///
    /// The corridor contacts the control's Z boundary and the target's X
    /// boundary. Equal rotations put those on perpendicular edge pairs (the
    /// corridor turns on its own); differing rotations put them on the same
    /// pair, where a straight corridor is valid only when it contacts the two
    /// patches from different directions — same-direction contacts on a
    /// straight strip leave no corner for the Z-to-X boundary type change.
    pub fn route_merge(&self, a: Slot, b: Slot, reserved: &FxHashSet<Cell>) -> Option<Corridor> {
        let (ca, cb) = (self.cell_of(a), self.cell_of(b));
        let (ra, rb) = (self.rotation_of(a), self.rotation_of(b));
        let free = Freeness {
            grid: self,
            reserved,
        };
        for sa in sides_of(z_pair(ra)) {
            let start = side_cell(ca, sa);
            if !free.has(start) {
                continue;
            }
            for sb in sides_of(x_pair(rb)) {
                let goal = side_cell(cb, sb);
                if !free.has(goal) {
                    continue;
                }
                if let Some(path) = self.find_path_dense(&free, start, goal) {
                    if sa == sb && collinear(path.iter().map(|c| (c.row, c.col))) {
                        continue;
                    }
                    return Some(Corridor { path });
                }
            }
        }
        None
    }

    /// Shortest 4-neighbour path from `start` to `goal` through `free` —
    /// [`find_path`]'s BFS on the thread-local dense scratch, allocating only
    /// the returned path.
    fn find_path_dense(&self, free: &Freeness, start: Cell, goal: Cell) -> Option<Vec<Cell>> {
        if !free.has(start) || !free.has(goal) {
            return None;
        }
        let stride = self.bits_stride;
        let cells = ((self.n as i32 + 3) * stride) as usize;
        let cell_at = |i: u32| Cell::new(i as i32 / stride - 1, i as i32 % stride - 1);
        BFS_SCRATCH.with(|sc| {
            let sc = &mut *sc.borrow_mut();
            sc.begin(cells);
            let si = self.bit_idx(start)? as u32;
            sc.stamp[si as usize] = sc.epoch;
            sc.parent[si as usize] = u32::MAX;
            sc.queue.push_back(si);
            while let Some(ci) = sc.queue.pop_front() {
                let cur = cell_at(ci);
                if cur == goal {
                    let mut path = vec![cur];
                    let mut i = ci;
                    while sc.parent[i as usize] != u32::MAX {
                        i = sc.parent[i as usize];
                        path.push(cell_at(i));
                    }
                    path.reverse();
                    return Some(path);
                }
                for side in [Side::N, Side::S, Side::W, Side::E] {
                    let nxt = side_cell(cur, side);
                    if !free.has(nxt) {
                        continue;
                    }
                    let Some(ni) = self.bit_idx(nxt) else {
                        continue;
                    };
                    if sc.stamp[ni] != sc.epoch {
                        sc.stamp[ni] = sc.epoch;
                        sc.parent[ni] = ci;
                        sc.queue.push_back(ni as u32);
                    }
                }
            }
            None
        })
    }

    /// Free cells on `a`'s Z-boundary under the current config — the candidate
    /// ancilla sites for a magic merge that needs no reshape.
    fn ancilla_sites(&self, a: Slot) -> Vec<Cell> {
        let ca = self.cell_of(a);
        sides_of(z_pair(self.rotation_of(a)))
            .into_iter()
            .map(|s| side_cell(ca, s))
            .filter(|c| self.routing.contains(c))
            .collect()
    }

    /// Candidate magic-ancilla cells for `slot`, each with the chain of free
    /// cells linking it back to the Z-boundary. Starts from the boundary sites
    /// and walks the corridor through free space, skipping any `reserved` cell;
    /// returns up to `limit` candidates, nearest first. Empty means the boundary
    /// touches no free space — the caller must reshape.
    pub fn ancilla_candidates(
        &self,
        slot: Slot,
        reserved: &FxHashSet<Cell>,
        limit: usize,
    ) -> Vec<(Cell, Vec<Cell>)> {
        let entries: Vec<Cell> = self
            .ancilla_sites(slot)
            .into_iter()
            .filter(|c| !reserved.contains(c))
            .collect();
        if entries.is_empty() {
            return Vec::new();
        }
        let free = Freeness {
            grid: self,
            reserved,
        };
        bfs_candidates(&entries, &free, limit)
    }
}

/// BFS from `entries` through `free`, returning up to `limit` `(cell, chain)`
/// pairs where `chain` links `cell` back to its entry.
fn bfs_candidates(entries: &[Cell], free: &Freeness, limit: usize) -> Vec<(Cell, Vec<Cell>)> {
    let grid = free.grid;
    let stride = grid.bits_stride;
    let cells = ((grid.n() as i32 + 3) * stride) as usize;
    let cell_at = |i: u32| Cell::new(i as i32 / stride - 1, i as i32 % stride - 1);
    let mut out: Vec<(Cell, Vec<Cell>)> = entries.iter().map(|&e| (e, Vec::new())).collect();
    BFS_SCRATCH.with(|sc| {
        let sc = &mut *sc.borrow_mut();
        sc.begin(cells);
        for &e in entries {
            if let Some(i) = grid.bit_idx(e) {
                sc.stamp[i] = sc.epoch;
                sc.parent[i] = u32::MAX;
                sc.queue.push_back(i as u32);
            }
        }
        'bfs: while let Some(ci) = sc.queue.pop_front() {
            if out.len() >= limit {
                break;
            }
            let cur = cell_at(ci);
            for side in [Side::N, Side::S, Side::W, Side::E] {
                let nxt = side_cell(cur, side);
                if !free.has(nxt) {
                    continue;
                }
                let Some(ni) = grid.bit_idx(nxt) else {
                    continue;
                };
                if sc.stamp[ni] != sc.epoch {
                    sc.stamp[ni] = sc.epoch;
                    sc.parent[ni] = ci;
                    let mut chain: Vec<Cell> = vec![cur];
                    let mut i = ci;
                    while sc.parent[i as usize] != u32::MAX {
                        i = sc.parent[i as usize];
                        chain.push(cell_at(i));
                    }
                    chain.reverse();
                    out.push((nxt, chain));
                    sc.queue.push_back(ni as u32);
                    if out.len() >= limit {
                        break 'bfs;
                    }
                }
            }
        }
    });
    out
}

/// A routed merge corridor: the cells linking the control's Z boundary to the
/// target's X boundary.
#[derive(Debug, Clone)]
pub struct Corridor {
    pub path: Vec<Cell>,
}

/// A teleported-CNOT route. `ctrl_chain` runs from a Z-boundary entry of the
/// control to `ctrl_half` inclusive (likewise `tgt_chain` from an X-boundary
/// entry of the target); `prep_path` is the interior of the strip the Bell
/// pair splits from, whose turn parity matches the halves' orientations.
#[derive(Debug, Clone)]
pub struct TeleRoute {
    pub ctrl_half: Cell,
    pub tgt_half: Cell,
    pub ctrl_chain: Vec<Cell>,
    pub tgt_chain: Vec<Cell>,
    pub prep_path: Vec<Cell>,
    pub rot_ctrl: Rotation,
    pub rot_tgt: Rotation,
    pub kind: BellKind,
}

impl SlideGrid {
    /// Candidate teleported-CNOT routes from control `a` to target `b` under
    /// the current config, avoiding `reserved`. Two families:
    ///
    /// 1. **Entry halves** — each half born directly on its operand's boundary
    ///    entry, the prep strip running anywhere through free space; the entry
    ///    combination fixes both orientations, hence the strip's required turn
    ///    parity, found by a BFS over (cell, last-step axis, parity) states.
    /// 2. **Split halves** — grow a region from each operand's entries and
    ///    split the free space at any edge where the two regions meet (on a
    ///    one-wide corridor: split the snake). The single-edge prep strip has
    ///    zero turns, so it demands equal orientations — admissible exactly
    ///    when the two contact axes are perpendicular.
    ///
    /// Up to `limit` candidates, shortest first; the caller scores them by
    /// start time.
    pub fn tele_candidates(
        &self,
        a: Slot,
        b: Slot,
        reserved: &FxHashSet<Cell>,
        limit: usize,
    ) -> Vec<TeleRoute> {
        let free = Freeness {
            grid: self,
            reserved,
        };
        let (ca, cb) = (self.cell_of(a), self.cell_of(b));
        let entries = |cell: Cell, pair| -> Vec<Cell> {
            sides_of(pair)
                .into_iter()
                .map(|s| side_cell(cell, s))
                .filter(|&c| free.has(c))
                .collect()
        };
        let ctrl_entries = entries(ca, z_pair(self.rotation_of(a)));
        let tgt_entries = entries(cb, x_pair(self.rotation_of(b)));
        if ctrl_entries.is_empty() || tgt_entries.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();

        // Family 1: halves on the entries, parity-matched prep strip between.
        for &u in &ctrl_entries {
            // The ZZ merge meets the half on the side facing the control, so
            // that side lies on the half's Z pair.
            let rot_ctrl = rot_with_z_on(axis_between(u, ca));
            for &v in &tgt_entries {
                if v == u {
                    continue;
                }
                let rot_tgt = rot_with_x_on(axis_between(v, cb));
                let mut push = |prep_path: Vec<Cell>, kind: BellKind| {
                    out.push(TeleRoute {
                        ctrl_half: u,
                        tgt_half: v,
                        ctrl_chain: vec![u],
                        tgt_chain: vec![v],
                        prep_path,
                        rot_ctrl,
                        rot_tgt,
                        kind,
                    });
                };
                let odd = rot_ctrl != rot_tgt;
                if let Some(prep_path) = strip_between(&free, u, v, odd) {
                    // The parity rule is only sound for a simple width-one
                    // strip; a state-BFS path can revisit or run alongside
                    // itself, so degenerate strips are dropped.
                    if strip_is_simple(u, v, &prep_path) {
                        push(prep_path, BellKind::Split);
                    }
                }
                // Merge preps leave the orientations free but pin the
                // corridor's contact faces at both halves.
                if let Some(prep_path) =
                    merge_strip(self, &free, u, v, rot_ctrl.z_pair(), rot_tgt.z_pair())
                {
                    push(prep_path, BellKind::MergeZz);
                }
                if let Some(prep_path) =
                    merge_strip(self, &free, u, v, rot_ctrl.x_pair(), rot_tgt.x_pair())
                {
                    push(prep_path, BellKind::MergeXx);
                }
            }
        }

        // Family 2: split the free space at an edge between the two regions.
        let ctrl_region = bfs_region(self, &ctrl_entries, &free);
        let tgt_region = bfs_region(self, &tgt_entries, &free);
        for u in ctrl_region.reached() {
            for side in [Side::N, Side::S, Side::W, Side::E] {
                let v = side_cell(u, side);
                if !tgt_region.contains(v) {
                    continue;
                }
                let ctrl_chain = ctrl_region.chain_to(u);
                let tgt_chain = tgt_region.chain_to(v);
                let cells: HashSet<Cell> = ctrl_chain.iter().copied().collect();
                if tgt_chain.iter().any(|c| cells.contains(c)) {
                    continue;
                }
                // Contact sides: the chain neighbour (or the operand itself
                // for a length-one chain) fixes each half's orientation; the
                // zero-turn prep demands the two orientations be equal.
                let cn = ctrl_chain
                    .len()
                    .checked_sub(2)
                    .map(|i| ctrl_chain[i])
                    .unwrap_or(ca);
                let tn = tgt_chain
                    .len()
                    .checked_sub(2)
                    .map(|i| tgt_chain[i])
                    .unwrap_or(cb);
                let rot_ctrl = rot_with_z_on(axis_between(u, cn));
                let rot_tgt = rot_with_x_on(axis_between(v, tn));
                if rot_ctrl != rot_tgt {
                    continue;
                }
                out.push(TeleRoute {
                    ctrl_half: u,
                    tgt_half: v,
                    ctrl_chain,
                    tgt_chain,
                    prep_path: Vec::new(),
                    rot_ctrl,
                    rot_tgt,
                    kind: BellKind::Split,
                });
            }
        }

        out.sort_by_key(|r| {
            (
                r.ctrl_chain.len() + r.tgt_chain.len() + r.prep_path.len(),
                r.ctrl_half,
                r.tgt_half,
            )
        });
        out.truncate(limit);
        out
    }
}

/// Whether the unit step between two adjacent cells is vertical (row axis).
fn axis_between(from: Cell, to: Cell) -> bool {
    from.col == to.col
}

/// The rotation whose Z boundary lies on the given axis (vertical = the
/// row-wise N/S pair in patch terms).
fn rot_with_z_on(vertical: bool) -> Rotation {
    if vertical {
        Rotation::Xz
    } else {
        Rotation::Zx
    }
}

/// The rotation whose X boundary lies on the given axis.
fn rot_with_x_on(vertical: bool) -> Rotation {
    if vertical {
        Rotation::Zx
    } else {
        Rotation::Xz
    }
}

/// A BFS parent forest over the bordered grid, dense-indexed so region growth
/// and chain reconstruction never hash. Per-cell encoding: 0 = unreached,
/// 1 = a search root, `i + 2` = reached from the cell at dense index `i`.
struct DenseRegion {
    stride: i32,
    rows: i32,
    parent: Vec<u32>,
}

impl DenseRegion {
    fn new(grid: &SlideGrid) -> Self {
        let stride = grid.m() as i32 + 3;
        let rows = grid.n() as i32 + 3;
        Self {
            stride,
            rows,
            parent: vec![0; (stride * rows) as usize],
        }
    }

    #[inline]
    fn idx(&self, c: Cell) -> Option<usize> {
        let (r, k) = (c.row + 1, c.col + 1);
        if r < 0 || k < 0 || r >= self.rows || k >= self.stride {
            return None;
        }
        Some((r * self.stride + k) as usize)
    }

    #[inline]
    fn cell(&self, i: usize) -> Cell {
        Cell::new(i as i32 / self.stride - 1, i as i32 % self.stride - 1)
    }

    #[inline]
    fn contains(&self, c: Cell) -> bool {
        self.idx(c).is_some_and(|i| self.parent[i] != 0)
    }

    /// Reached cells in dense-index order. The callers' outputs are invariant
    /// to enumeration order (candidates are totally ordered before use).
    fn reached(&self) -> impl Iterator<Item = Cell> + '_ {
        self.parent
            .iter()
            .enumerate()
            .filter(|(_, &p)| p != 0)
            .map(|(i, _)| self.cell(i))
    }

    /// The entry-to-`cell` chain through the forest, inclusive.
    fn chain_to(&self, cell: Cell) -> Vec<Cell> {
        let mut chain = vec![cell];
        let mut i = self.idx(cell).expect("cell in region");
        while self.parent[i] >= 2 {
            i = (self.parent[i] - 2) as usize;
            chain.push(self.cell(i));
        }
        chain.reverse();
        chain
    }
}

/// BFS from `entries` through `free`, recording each reached cell's parent.
fn bfs_region(grid: &SlideGrid, entries: &[Cell], free: &Freeness) -> DenseRegion {
    bfs_region_where(grid, entries, |c| free.has(c))
}

/// [`bfs_region`] over an arbitrary membership predicate.
fn bfs_region_where(
    grid: &SlideGrid,
    entries: &[Cell],
    free: impl Fn(Cell) -> bool,
) -> DenseRegion {
    let mut region = DenseRegion::new(grid);
    let mut queue: VecDeque<Cell> = VecDeque::new();
    for &e in entries {
        if let Some(i) = region.idx(e) {
            region.parent[i] = 1;
            queue.push_back(e);
        }
    }
    while let Some(cur) = queue.pop_front() {
        let ci = region.idx(cur).expect("queued cell in bounds") as u32;
        for side in [Side::N, Side::S, Side::W, Side::E] {
            let nxt = side_cell(cur, side);
            if !free(nxt) {
                continue;
            }
            if let Some(i) = region.idx(nxt) {
                if region.parent[i] == 0 {
                    region.parent[i] = ci + 2;
                    queue.push_back(nxt);
                }
            }
        }
    }
    region
}

/// Interior of a merge-prep corridor from `u` to `v` through `free`: a
/// connected path whose first cell touches `u` across `pair_u` and whose last
/// touches `v` across `pair_v` (adjacent halves qualify when their shared
/// edge lies on both pairs). Unlike a split strip, the corridor measures a
/// like-type joint operator, so its shape is otherwise unconstrained.
fn merge_strip(
    grid: &SlideGrid,
    free: &Freeness,
    u: Cell,
    v: Cell,
    pair_u: crate::ir::physical::EdgePair,
    pair_v: crate::ir::physical::EdgePair,
) -> Option<Vec<Cell>> {
    let on_pair =
        |from: Cell, to: Cell, pair| sides_of(pair).into_iter().any(|s| side_cell(from, s) == to);
    if on_pair(u, v, pair_u) && on_pair(v, u, pair_v) {
        return Some(Vec::new());
    }
    let in_domain = |c: Cell| free.has(c) && c != u && c != v;
    let starts: Vec<Cell> = sides_of(pair_u)
        .into_iter()
        .map(|s| side_cell(u, s))
        .filter(|&c| in_domain(c))
        .collect();
    let goals: Vec<Cell> = sides_of(pair_v)
        .into_iter()
        .map(|s| side_cell(v, s))
        .filter(|&c| in_domain(c))
        .collect();
    if starts.is_empty() || goals.is_empty() {
        return None;
    }
    let region = bfs_region_where(grid, &starts, in_domain);
    goals
        .iter()
        .filter(|&&g| region.contains(g))
        .map(|&g| region.chain_to(g))
        .min_by_key(|c| c.len())
}

/// Whether `[u] + interior + [v]` is a simple width-one strip: all cells
/// distinct and no two non-consecutive cells edge-adjacent.
fn strip_is_simple(u: Cell, v: Cell, interior: &[Cell]) -> bool {
    let mut cells = Vec::with_capacity(interior.len() + 2);
    cells.push(u);
    cells.extend(interior.iter().copied());
    cells.push(v);
    let distinct: HashSet<Cell> = cells.iter().copied().collect();
    if distinct.len() != cells.len() {
        return false;
    }
    for i in 0..cells.len() {
        for j in i + 2..cells.len() {
            let (a, b) = (cells[i], cells[j]);
            if (a.row - b.row).abs() + (a.col - b.col).abs() == 1 {
                return false;
            }
        }
    }
    true
}

/// Interior of a simple width-one strip from `u` to `v` through `free`, whose
/// total turn count has the requested parity — BFS over
/// `(cell, last-step axis, parity)` states. `None` if no such strip exists.
fn strip_between(free: &Freeness, u: Cell, v: Cell, odd: bool) -> Option<Vec<Cell>> {
    // State: (cell, vertical last step?, odd turns so far?), packed as
    // cell_idx * 4 + vertical * 2 + parity on the strip lanes of the scratch.
    let grid = free.grid;
    let stride = grid.bits_stride;
    let cells = ((grid.n() as i32 + 3) * stride) as usize;
    let cell_at = |si: u32| {
        let i = (si / 4) as i32;
        Cell::new(i / stride - 1, i % stride - 1)
    };
    let pack = |i: usize, vertical: bool, parity: bool| {
        (i * 4 + (vertical as usize) * 2 + parity as usize) as u32
    };
    BFS_SCRATCH.with(|sc| {
        let sc = &mut *sc.borrow_mut();
        sc.begin(cells);
        for side in [Side::N, Side::S, Side::W, Side::E] {
            let n = side_cell(u, side);
            let vertical = matches!(side, Side::N | Side::S);
            if n == v {
                if !odd {
                    return Some(Vec::new()); // adjacent halves: zero turns
                }
                continue;
            }
            if free.has(n) {
                let Some(i) = grid.bit_idx(n) else { continue };
                let st = pack(i, vertical, false);
                if sc.strip_stamp[st as usize] != sc.epoch {
                    sc.strip_stamp[st as usize] = sc.epoch;
                    sc.strip_parent[st as usize] = u32::MAX;
                    sc.queue.push_back(st);
                }
            }
        }
        while let Some(st) = sc.queue.pop_front() {
            let cell = cell_at(st);
            let vertical = st & 2 != 0;
            let parity = st & 1 != 0;
            for side in [Side::N, Side::S, Side::W, Side::E] {
                let n = side_cell(cell, side);
                let n_vertical = matches!(side, Side::N | Side::S);
                let n_parity = parity != (n_vertical != vertical);
                if n == v {
                    if n_parity == odd {
                        let mut interior = vec![cell];
                        let mut cur = st;
                        while sc.strip_parent[cur as usize] != u32::MAX {
                            cur = sc.strip_parent[cur as usize];
                            interior.push(cell_at(cur));
                        }
                        interior.reverse();
                        return Some(interior);
                    }
                    continue;
                }
                if n == u || !free.has(n) {
                    continue;
                }
                let Some(ni) = grid.bit_idx(n) else { continue };
                let next = pack(ni, n_vertical, n_parity);
                if sc.strip_stamp[next as usize] != sc.epoch {
                    sc.strip_stamp[next as usize] = sc.epoch;
                    sc.strip_parent[next as usize] = st;
                    sc.queue.push_back(next);
                }
            }
        }
        None
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_at_nw() {
        let g = SlideGrid::new_nw(3, 3);
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(g.cell_of(Slot::new(i, j)), Cell::new(i, j));
            }
        }
        assert_eq!(g.free().len(), 3 + 3 + 1);
    }

    #[test]
    fn rotation_flip_tracks() {
        let mut g = SlideGrid::new_nw(2, 2);
        assert_eq!(g.rotation_of(Slot::new(0, 0)), Rotation::Xz);
        g.flip_rotation(Slot::new(0, 0));
        assert_eq!(g.rotation_of(Slot::new(0, 0)), Rotation::Zx);
    }

    #[test]
    fn route_merge_serves_a_corridor_adjacent_pair() {
        // NW corridor is the L on the south + east edges. A bottom-row control
        // touches it on its south face (Z boundary), a right-column target on
        // its east face (X boundary); the merge bends through the corner with
        // no reshape.
        let mut g = SlideGrid::new_nw(3, 3);
        for i in 0..3 {
            for j in 0..3 {
                g.bind(LogicalQubit((i * 3 + j) as u32), Slot::new(i, j));
            }
        }
        let none = FxHashSet::default();
        let c = g
            .route_merge(Slot::new(2, 1), Slot::new(1, 2), &none)
            .expect("standing config serves it");
        assert!(!c.path.is_empty());
        // The same pair with roles swapped puts the required faces against
        // occupied cells: the control's Z boundary is buried.
        assert!(g
            .route_merge(Slot::new(1, 2), Slot::new(2, 1), &none)
            .is_none());
        // The buried top-left qubit can't reach the corridor in place.
        assert!(g
            .route_merge(Slot::new(0, 0), Slot::new(2, 2), &none)
            .is_none());
    }
}
