//! Coordinate vocabulary and the pure two-array geometry.
//!
//! Two coordinate frames meet here. A [`Slot`] is a virtual data-grid index; a
//! [`Cell`] is a physical lattice position. The configuration `(a, b)` is the
//! only thing that maps one to the other ([`positions`]). Everything in this
//! module is a pure function of `(a, b)` plus a slot or cell — no state.
//!
//! Coordinates are `(row, col)`: row grows south, col grows east. The IR uses
//! `(x, y)` with `+y` north; [`patch`] is the single flip between the two.

use std::collections::{HashMap, HashSet, VecDeque};

use rustc_hash::FxHashMap;

pub use crate::ir::physical::EdgePair;
use crate::ir::physical::{PhysicalQubit, Rotation};
use crate::twoarray::{Completion, Pin};

/// The X-boundary edge pair for a rotation.
pub fn x_pair(rot: Rotation) -> EdgePair {
    rot.x_pair()
}

/// The Z-boundary edge pair for a rotation.
pub fn z_pair(rot: Rotation) -> EdgePair {
    rot.z_pair()
}

/// The two physical sides of an edge pair.
pub fn sides_of(pair: EdgePair) -> [Side; 2] {
    match pair {
        EdgePair::Ns => [Side::N, Side::S],
        EdgePair::We => [Side::W, Side::E],
    }
}

/// A lattice cell, `(row, col)` with row growing south and col growing east.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Cell {
    pub row: i32,
    pub col: i32,
}

impl Cell {
    pub const fn new(row: i32, col: i32) -> Self {
        Self { row, col }
    }
}

/// A virtual data-grid index `(row, col)`. A distinct type from a physical
/// [`Cell`] so a lattice cell can never be used where a grid index belongs:
/// the configuration `(a, b)` is the only thing that maps one to the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Slot {
    pub row: i32,
    pub col: i32,
}

impl Slot {
    pub const fn new(row: i32, col: i32) -> Self {
        Self { row, col }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    N,
    S,
    W,
    E,
}

impl Side {
    pub const fn offset(self) -> (i32, i32) {
        match self {
            Side::N => (-1, 0),
            Side::S => (1, 0),
            Side::W => (0, -1),
            Side::E => (0, 1),
        }
    }

    pub const fn mirrored(self) -> Side {
        match self {
            Side::N => Side::N,
            Side::S => Side::S,
            Side::W => Side::E,
            Side::E => Side::W,
        }
    }

    pub const fn opposite(self) -> Side {
        match self {
            Side::N => Side::S,
            Side::S => Side::N,
            Side::W => Side::E,
            Side::E => Side::W,
        }
    }
}

// ----------------------------- pure geometry primitives -----------------------------

/// Physical cell of every qubit for completed arrays `a` (rows) and `b` (cols).
pub fn positions(a: &[i32], b: &[i32]) -> HashMap<Slot, Cell> {
    let n = a.len() as i32;
    let m = b.len() as i32;
    let mut out = HashMap::with_capacity((n * m) as usize);
    for i in 0..n {
        for j in 0..m {
            let row = i + if i > b[j as usize] { 1 } else { 0 };
            let col = j + if j > a[i as usize] { 1 } else { 0 };
            out.insert(Slot::new(i, j), Cell::new(row, col));
        }
    }
    out
}

/// The corridor: all unoccupied cells of the `(n+1) x (m+1)` grid.
///
/// Always exactly `n + m + 1` cells, forming one connected staircase region
/// whose shape depends on `(a, b)`. A direct enumeration from `(a, b)`
/// would be O(n+m); this complement-of-occupied scan is O((n+1)(m+1)) and
/// adequate for the grids we use (n, m <= ~50).
pub fn free_cells(pos: &HashMap<Slot, Cell>, n: i32, m: i32) -> HashSet<Cell> {
    let occupied: HashSet<Cell> = pos.values().copied().collect();
    let mut out = HashSet::with_capacity((n + m + 1) as usize);
    for r in 0..=n {
        for c in 0..=m {
            if !occupied.contains(&Cell::new(r, c)) {
                out.insert(Cell::new(r, c));
            }
        }
    }
    out
}

pub fn side_cell(cell: Cell, side: Side) -> Cell {
    let (dr, dc) = side.offset();
    Cell::new(cell.row + dr, cell.col + dc)
}

/// Shortest 4-neighbour path from `start` to `goal` within `free`, or `None`.
pub fn find_path(free: impl Fn(Cell) -> bool, start: Cell, goal: Cell) -> Option<Vec<Cell>> {
    if !free(start) || !free(goal) {
        return None;
    }
    let mut prev: FxHashMap<Cell, Option<Cell>> = FxHashMap::default();
    prev.insert(start, None);
    let mut queue: VecDeque<Cell> = VecDeque::new();
    queue.push_back(start);
    while let Some(cur) = queue.pop_front() {
        if cur == goal {
            let mut path = vec![cur];
            let mut c = cur;
            while let Some(Some(p)) = prev.get(&c).copied() {
                path.push(p);
                c = p;
            }
            path.reverse();
            return Some(path);
        }
        for side in [Side::N, Side::S, Side::W, Side::E] {
            let nxt = side_cell(cur, side);
            if free(nxt) && !prev.contains_key(&nxt) {
                prev.insert(nxt, Some(cur));
                queue.push_back(nxt);
            }
        }
    }
    None
}

/// `(side, pin)` choices for touching the corridor at `q`, nearer side first.
pub fn side_options(q: Slot, partner: Slot, edge_pair: EdgePair) -> Vec<(Side, Pin)> {
    let (i, j) = (q.row, q.col);
    let mut options: Vec<(Side, Pin)> = match edge_pair {
        EdgePair::We => vec![
            (Side::E, Pin::a(i as usize, j)),
            (Side::W, Pin::a(i as usize, j - 1)),
        ],
        EdgePair::Ns => vec![
            (Side::S, Pin::b(j as usize, i)),
            (Side::N, Pin::b(j as usize, i - 1)),
        ],
    };
    let nearer_first = match edge_pair {
        EdgePair::We => partner.col >= j,
        EdgePair::Ns => partner.row >= i,
    };
    if !nearer_first {
        options.reverse();
    }
    options.into_iter().filter(|(_, p)| p.value >= 0).collect()
}

pub fn mirror_qubit(q: Slot, m: i32) -> Slot {
    Slot::new(q.row, m - 1 - q.col)
}

pub fn mirror_cell(cell: Cell, m: i32) -> Cell {
    Cell::new(cell.row, m - cell.col)
}

/// All-NW start configuration: every qubit at its NW quadrant.
pub fn initial_arrays(n: i32, m: i32) -> Completion {
    Completion {
        a: vec![m - 1; n as usize],
        b: vec![n - 1; m as usize],
    }
}

/// The cell↔patch coordinate frame. Geometry is `(row, col)` with row growing
/// south; the IR is `(x, y)` with `+y` north. A `Frame` carries the data row
/// count that flips between them, so the conversion is a typed operation owned
/// by the grid rather than a bare integer threaded through call sites.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    rows: i32,
}

impl Frame {
    pub const fn new(rows: i32) -> Self {
        Self { rows }
    }

    /// Lattice cell `(row, col)` → physical patch `(x = col, y = rows - row)`.
    /// This flip is the only boundary between the geometry's `(row, col)` frame
    /// and the IR's `(x, y)` frame.
    pub fn patch(self, cell: Cell) -> PhysicalQubit {
        PhysicalQubit::new(cell.col, self.rows - cell.row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_arrays_have_nw_layout() {
        let comp = initial_arrays(3, 4);
        assert_eq!(comp.a, vec![3, 3, 3]);
        assert_eq!(comp.b, vec![2, 2, 2, 2]);
        let pos = positions(&comp.a, &comp.b);
        for i in 0..3 {
            for j in 0..4 {
                assert_eq!(pos[&Slot::new(i, j)], Cell::new(i, j));
            }
        }
    }

    #[test]
    fn free_cell_count_matches_n_plus_m_plus_one() {
        let comp = initial_arrays(3, 4);
        let pos = positions(&comp.a, &comp.b);
        let free = free_cells(&pos, 3, 4);
        assert_eq!(free.len(), 3 + 4 + 1);
    }

    #[test]
    fn side_cell_offsets() {
        assert_eq!(side_cell(Cell::new(2, 2), Side::N), Cell::new(1, 2));
        assert_eq!(side_cell(Cell::new(2, 2), Side::S), Cell::new(3, 2));
        assert_eq!(side_cell(Cell::new(2, 2), Side::W), Cell::new(2, 1));
        assert_eq!(side_cell(Cell::new(2, 2), Side::E), Cell::new(2, 3));
    }

    #[test]
    fn find_path_in_open_region() {
        let mut free = HashSet::new();
        for r in 0..3 {
            for c in 0..3 {
                free.insert(Cell::new(r, c));
            }
        }
        let p = find_path(|c| free.contains(&c), Cell::new(0, 0), Cell::new(2, 2)).unwrap();
        assert_eq!(p.first(), Some(&Cell::new(0, 0)));
        assert_eq!(p.last(), Some(&Cell::new(2, 2)));
        assert_eq!(p.len(), 5);
    }

    #[test]
    fn find_path_disconnected() {
        let mut free = HashSet::new();
        free.insert(Cell::new(0, 0));
        free.insert(Cell::new(2, 2));
        assert!(find_path(|c| free.contains(&c), Cell::new(0, 0), Cell::new(2, 2)).is_none());
    }

    #[test]
    fn side_options_drop_inexpressible() {
        let opts = side_options(Slot::new(1, 0), Slot::new(1, 2), EdgePair::We);
        assert!(opts.iter().all(|(_, p)| p.value >= 0));
        assert_eq!(opts[0].0, Side::E);
    }
}
