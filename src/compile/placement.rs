//! Placement pass: bind each logical qubit to a data slot before the serve loop
//! runs.
//!
//! The third of four passes. A [`PlacementPass`] binds each qubit to a slot on the
//! data region the [layout pass](crate::compile::layout) carved; the driver wraps
//! the bindings in a [`Placed`] — the router's sole spatial input. A placement is
//! consumed once, up front, and its returned order is load-bearing: the router
//! allocates each qubit's patch in that order, so the order fixes the emitted
//! `Alloc` sequence. Every binding must use a distinct slot inside the
//! `data_n × data_m` region — slots outside it, or two qubits on one slot, corrupt
//! the slide grid the rest of the pipeline reads.

use std::collections::HashMap;

use crate::compile::compiler::PlacementKind;
use crate::compile::geometry::Slot;
use crate::ir::circuit::Circuit;
use crate::ir::logical::{LogicalOp, LogicalQubit};

/// A placed circuit: the data region the router runs on, and every qubit's slot in
/// it. The router never sizes a grid or places a qubit — it consumes this. Patches
/// = data region + one corridor row and column.
#[derive(Debug, Clone)]
pub struct Placed {
    pub data_n: u32,
    pub data_m: u32,
    pub qubits: Vec<(LogicalQubit, Slot)>,
}

/// Bind each logical qubit to a data slot on a `data_n × data_m` region. New
/// strategies are new types; the [factory](PlacementKind::build) is the only place
/// that knows the catalog.
///
/// The returned vector is the alloc order. Implementations must return one entry
/// per qubit (`0 .. circuit.num_qubits()`), each on a distinct slot within the
/// region.
pub trait PlacementPass {
    fn place(&self, circuit: &Circuit, data_n: u32, data_m: u32) -> Vec<(LogicalQubit, Slot)>;
}

impl PlacementKind {
    /// Construct the placement pass this selector names.
    pub fn build(self) -> Box<dyn PlacementPass> {
        match self {
            PlacementKind::RowMajor => Box::new(RowMajor),
            PlacementKind::InteractionAware => Box::new(InteractionAware),
            PlacementKind::InteractionSpread => Box::new(InteractionSpread),
        }
    }
}

/// The `index`-th data slot in row-major order on a `data_m`-wide grid.
fn row_major_slot(index: u32, data_m: u32) -> Slot {
    Slot::new((index / data_m) as i32, (index % data_m) as i32)
}

/// Bind qubit `q` to slot `(q / data_m, q % data_m)`, in ascending qubit order.
pub struct RowMajor;

impl PlacementPass for RowMajor {
    fn place(&self, circuit: &Circuit, _data_n: u32, data_m: u32) -> Vec<(LogicalQubit, Slot)> {
        (0..circuit.num_qubits())
            .map(|q| (LogicalQubit(q), row_major_slot(q, data_m)))
            .collect()
    }
}

/// Place qubits that interact often near each other: order qubits by a greedy
/// walk over the CNOT interaction graph, then drop that order into the row-major
/// slots so consecutive walk neighbours land in adjacent cells.
pub struct InteractionAware;

impl PlacementPass for InteractionAware {
    fn place(&self, circuit: &Circuit, _data_n: u32, data_m: u32) -> Vec<(LogicalQubit, Slot)> {
        interaction_order(circuit)
            .into_iter()
            .enumerate()
            .map(|(i, q)| (q, row_major_slot(i as u32, data_m)))
            .collect()
    }
}

/// Place qubits on an exact stride-`s` sublattice, so every patch is followed by
/// `s - 1` free cells in each direction — a guaranteed moat for parallel magic
/// cultivation and routing. Pairs with the [`Moat`](crate::compile::layout::Moat)
/// layout, which sizes the region to fit this lattice. The stride is explicit, so
/// the moat never collapses and timespan falls monotonically as `s` grows;
/// [`DensityPlacement`] is the continuous, load-aware generalisation.
pub struct MoatPlacement {
    pub stride: u32,
}

impl PlacementPass for MoatPlacement {
    fn place(&self, circuit: &Circuit, data_n: u32, data_m: u32) -> Vec<(LogicalQubit, Slot)> {
        let q = circuit.num_qubits();
        if q == 0 {
            return Vec::new();
        }
        let (dn, dm) = (data_n.max(1), data_m.max(1));
        let s = self.stride.max(1);
        // Patches that fit per row at stride `s`; the rows follow at the same stride.
        let cols = ((dm - 1) / s + 1).max(1);
        (0..q)
            .map(|i| {
                let r = ((i / cols) * s).min(dn - 1);
                let c = ((i % cols) * s).min(dm - 1);
                (LogicalQubit(i), Slot::new(r as i32, c as i32))
            })
            .collect()
    }
}

/// Place qubits evenly across the whole `data_n x data_m` region: the occupied
/// rows spread uniformly over `data_n` and columns over `data_m`, leaving the gaps
/// as routing corridors. The spacing falls out of the region size and qubit count —
/// a larger region yields wider, evenly distributed moats, with no stride knob.
/// Pairs with the [`Rect`](crate::compile::layout::Rect) layout, which names the
/// region directly so the rectangle size is the dial.
/// The paper's "spreading" placement (CLI tag `spreading`, legacy `even`).
pub struct EvenPlacement;

impl PlacementPass for EvenPlacement {
    fn place(&self, circuit: &Circuit, data_n: u32, data_m: u32) -> Vec<(LogicalQubit, Slot)> {
        let q = circuit.num_qubits();
        if q == 0 {
            return Vec::new();
        }
        let (dn, dm) = (data_n.max(1), data_m.max(1));
        // A `rows x cols` qubit grid that fits the region and matches its shape.
        // `cols >= ceil(q / dn)` forces `rows = ceil(q / cols) <= dn`, so every
        // occupied line lands on a distinct row and column (no collisions).
        let cols_aspect = ((q as f64 * dm as f64 / dn as f64).sqrt().ceil() as u32).max(1);
        let cols = cols_aspect.max(q.div_ceil(dn)).clamp(1, dm);
        let rows = q.div_ceil(cols);
        (0..q)
            .map(|i| {
                let (ri, ci) = (i / cols, i % cols);
                // Spread the occupied rows/columns uniformly across the region.
                let r = if rows > 1 {
                    ri * (dn - 1) / (rows - 1)
                } else {
                    0
                };
                let c = if cols > 1 {
                    ci * (dm - 1) / (cols - 1)
                } else {
                    0
                };
                (LogicalQubit(i), Slot::new(r as i32, c as i32))
            })
            .collect()
    }
}

/// Place qubits on a packed core diluted with evenly spaced free lanes, giving the
/// busiest patches the lane-adjacent cells. Pairs with the
/// [`Density`](crate::compile::layout::Density) layout: the region it sizes carries
/// `data_n - ceil(sqrt q)` free rows (and likewise columns), which this spreads into
/// connected lanes. A patch's load is its merge-bearing gate count (CNOTs + T/S), so
/// the patches that bottleneck cultivation and routing get the free workspace while
/// idle ones pack the interior. The free-cell budget is therefore spent where it
/// pays, giving a continuous footprint<->timestep dial rather than the all-or-nothing
/// stride of [`MoatPlacement`].
/// The paper's "density-first" placement (CLI tag `density`).
pub struct DensityPlacement;

impl PlacementPass for DensityPlacement {
    fn place(&self, circuit: &Circuit, data_n: u32, data_m: u32) -> Vec<(LogicalQubit, Slot)> {
        let q = circuit.num_qubits();
        if q == 0 {
            return Vec::new();
        }
        let (base_n, base_m) = base_dims(q, data_n, data_m);
        let (dn, dm) = (data_n.max(base_n), data_m.max(base_m));
        let row_free = free_lanes(dn, dn.saturating_sub(base_n));
        let col_free = free_lanes(dm, dm.saturating_sub(base_m));

        // Data cells (rows and columns that are not lanes), scored by how many free
        // orthogonal neighbours they have — the cultivation/routing workspace.
        let mut cells: Vec<(i32, u32, u32)> = Vec::new();
        for r in (0..dn).filter(|&r| !row_free[r as usize]) {
            for c in (0..dm).filter(|&c| !col_free[c as usize]) {
                let score = adjacent_lanes(&row_free, r) + adjacent_lanes(&col_free, c);
                cells.push((-(score as i32), r, c));
            }
        }
        cells.sort_unstable();

        // Hottest qubit to highest-workspace cell.
        let load = qubit_load(circuit);
        let mut order: Vec<u32> = (0..q).collect();
        order.sort_unstable_by(|&a, &b| load[b as usize].cmp(&load[a as usize]).then(a.cmp(&b)));
        order
            .iter()
            .zip(cells.iter())
            .map(|(&qb, &(_, r, c))| (LogicalQubit(qb), Slot::new(r as i32, c as i32)))
            .collect()
    }
}

/// Pack the qubits into a compact stride-capped lattice anchored at one corner of
/// the data region, leaving the rest of the region as free routing space.
///
/// Pairs with the [`Fill`](crate::compile::layout::Fill) layout, which claims the
/// whole chip grid as the data region. Spreading `q` qubits across that entire
/// region (as [`DensityPlacement`] does) is right when the circuit has the
/// merge-parallelism to use far-apart lanes, but a small circuit on a large chip
/// then pays long merge corridors for parallelism it never exercises. This instead
/// bounds the gap between adjacent occupied slots: the stride is `min(3, s_fit)`,
/// where `s_fit` is the largest stride whose `ceil(sqrt q)`-per-side lattice still
/// fits the region, so adjacent qubits are at most two free cells apart. The unused
/// far side of the region stays phantom — free corridor concentrated at the edges,
/// available when routing needs it but never lengthening the data merges.
///
/// On a tight or matched chip `s_fit` is small (often 1), so the lattice is the same
/// packed core [`DensityPlacement`] would produce; the cap only bites on the
/// small-circuit/large-chip corner where the spread would otherwise run wild.
pub struct CompactCorePlacement;

impl PlacementPass for CompactCorePlacement {
    fn place(&self, circuit: &Circuit, data_n: u32, data_m: u32) -> Vec<(LogicalQubit, Slot)> {
        let q = circuit.num_qubits();
        if q == 0 {
            return Vec::new();
        }
        let (dn, dm) = (data_n.max(1), data_m.max(1));
        let cols = crate::compile::layout::isqrt_ceil(q).max(1).min(dm);
        let rows = q.div_ceil(cols).max(1);
        // Largest stride whose lattice still fits the region in each dimension; a
        // single line needs no spacing, so a span of one tolerates any stride.
        let stride_fit = |lines: u32, extent: u32| {
            if lines <= 1 {
                u32::MAX
            } else {
                (extent.saturating_sub(1)) / (lines - 1)
            }
        };
        let s = stride_fit(cols, dm)
            .min(stride_fit(rows, dn))
            .clamp(1, STRIDE_CAP);
        // Order qubits by load so the busiest land first; with a uniform moat the
        // order only sets which corner-near cells fill, matching DensityPlacement's
        // load-first convention.
        let load = qubit_load(circuit);
        let mut order: Vec<u32> = (0..q).collect();
        order.sort_unstable_by(|&a, &b| load[b as usize].cmp(&load[a as usize]).then(a.cmp(&b)));
        order
            .iter()
            .enumerate()
            .map(|(i, &qb)| {
                let i = i as u32;
                let r = ((i / cols) * s).min(dn - 1);
                let c = ((i % cols) * s).min(dm - 1);
                (LogicalQubit(qb), Slot::new(r as i32, c as i32))
            })
            .collect()
    }
}

/// Maximum stride [`CompactCorePlacement`] places at: a stride of three leaves two
/// free cells between adjacent occupied slots, enough for parallel cultivation and a
/// merge corridor without lengthening the data merges.
const STRIDE_CAP: u32 = 3;

/// Place qubits on the same spaced lattice as [`DensityPlacement`], but order them by
/// the interaction graph instead of by load: strongly-interacting qubits land on
/// adjacent lattice cells, keeping the merge corridors between them short. A greedy
/// interaction-graph walk gives a 1-D clustering; a boustrophedon (snake) traversal
/// of the data cells maps it onto the 2-D lattice so consecutive (interacting) qubits
/// stay neighbours. This targets the routing-bound, low-magic circuits where corridor
/// length — not magic throughput — sets the makespan.
/// The paper's "locality-first" placement (CLI tag `locality`, legacy `spread`).
pub struct InteractionSpread;

impl PlacementPass for InteractionSpread {
    fn place(&self, circuit: &Circuit, data_n: u32, data_m: u32) -> Vec<(LogicalQubit, Slot)> {
        let q = circuit.num_qubits();
        if q == 0 {
            return Vec::new();
        }
        let (base_n, base_m) = base_dims(q, data_n, data_m);
        let (dn, dm) = (data_n.max(base_n), data_m.max(base_m));
        let row_free = free_lanes(dn, dn.saturating_sub(base_n));
        let col_free = free_lanes(dm, dm.saturating_sub(base_m));
        let data_rows: Vec<u32> = (0..dn).filter(|&r| !row_free[r as usize]).collect();
        let data_cols: Vec<u32> = (0..dm).filter(|&c| !col_free[c as usize]).collect();

        // Snake the data cells so consecutive cells are 2-D neighbours.
        let mut cells: Vec<(u32, u32)> = Vec::with_capacity(data_rows.len() * data_cols.len());
        for (i, &r) in data_rows.iter().enumerate() {
            if i.is_multiple_of(2) {
                cells.extend(data_cols.iter().map(|&c| (r, c)));
            } else {
                cells.extend(data_cols.iter().rev().map(|&c| (r, c)));
            }
        }

        interaction_order(circuit)
            .into_iter()
            .zip(cells)
            .map(|(qb, (r, c))| (qb, Slot::new(r as i32, c as i32)))
            .collect()
    }
}

/// Per-dimension base lattice (`base_n` rows, `base_m` cols) the qubits pack into,
/// matched to the data region's aspect so `base_n * base_m >= q`. A square region
/// (`data_n == data_m`) keeps the `ceil(sqrt q)`-per-side packing unchanged; a
/// rectangular region splits the count to its aspect, so a wide region never leaves a
/// dimension too short to hold the qubits.
fn base_dims(q: u32, data_n: u32, data_m: u32) -> (u32, u32) {
    let b = crate::compile::layout::isqrt_ceil(q).max(1);
    if data_n == data_m {
        return (b, b);
    }
    let base_n = ((q as f64 * data_n as f64 / data_m.max(1) as f64)
        .sqrt()
        .ceil() as u32)
        .max(1);
    let base_m = q.div_ceil(base_n).max(1);
    (base_n, base_m)
}

/// Mark `free` of `total` lines as lanes, spread as evenly as possible. With
/// `free <= total / 2` (the [`Density`](crate::compile::layout::Density) range) the
/// spacing is at least two, so no two lanes collide.
fn free_lanes(total: u32, free: u32) -> Vec<bool> {
    let mut lane = vec![false; total as usize];
    if free > 0 && free <= total {
        for j in 0..free as u64 {
            let pos = (j * total as u64 + total as u64 / 2) / free as u64;
            lane[(pos as usize).min(total as usize - 1)] = true;
        }
    }
    lane
}

/// Number of `lane`-marked lines orthogonally adjacent to line `i`.
fn adjacent_lanes(lane: &[bool], i: u32) -> u32 {
    let i = i as usize;
    u32::from(i > 0 && lane[i - 1]) + u32::from(i + 1 < lane.len() && lane[i + 1])
}

/// Per-qubit merge-bearing load: CNOT incidences plus T/S gates, the gates that
/// drive routing and cultivation. Local Cliffords carry no load.
fn qubit_load(circuit: &Circuit) -> Vec<u64> {
    let mut load = vec![0u64; circuit.num_qubits() as usize];
    for op in circuit.ops() {
        match *op {
            LogicalOp::Cnot { control, target } => {
                load[control.0 as usize] += 1;
                load[target.0 as usize] += 1;
            }
            LogicalOp::T { qubit, .. } | LogicalOp::S { qubit, .. } => {
                load[qubit.0 as usize] += 1;
            }
            _ => {}
        }
    }
    load
}

/// A visitation order over the qubits that keeps heavily-interacting qubits
/// adjacent: a permutation of `0 .. num_qubits`.
///
/// Greedy clustering — repeatedly take the unplaced qubit with the most edge
/// weight to the already-placed set (ties: higher total degree, then lower id).
/// With no placed neighbours yet this picks the highest-degree qubit, so it
/// seeds each connected component at its hub; qubits in no CNOT (degree 0) fall
/// out last in ascending id.
fn interaction_order(circuit: &Circuit) -> Vec<LogicalQubit> {
    let n = circuit.num_qubits() as usize;

    // Weighted interaction graph: edge weight = number of CNOTs on that pair.
    let mut weight: HashMap<(u32, u32), u32> = HashMap::new();
    for op in circuit.ops() {
        if let LogicalOp::Cnot { control, target } = *op {
            if control != target {
                let lo = control.0.min(target.0);
                let hi = control.0.max(target.0);
                *weight.entry((lo, hi)).or_insert(0) += 1;
            }
        }
    }
    let mut adj: Vec<Vec<(usize, u64)>> = vec![Vec::new(); n];
    let mut degree = vec![0u64; n];
    for (&(a, b), &w) in &weight {
        adj[a as usize].push((b as usize, w as u64));
        adj[b as usize].push((a as usize, w as u64));
        degree[a as usize] += w as u64;
        degree[b as usize] += w as u64;
    }

    let mut placed = vec![false; n];
    // Accumulated edge weight from each unplaced qubit to the placed set.
    let mut affinity = vec![0u64; n];
    let mut order: Vec<LogicalQubit> = Vec::with_capacity(n);
    while order.len() < n {
        // Key (affinity, degree, lower id). `usize::MAX - q` orders lower ids
        // first when affinity and degree tie.
        let key = |q: usize| (affinity[q], degree[q], usize::MAX - q);
        let next = (0..n)
            .filter(|&q| !placed[q])
            .max_by_key(|&q| key(q))
            .expect("an unplaced qubit remains while order is incomplete");
        placed[next] = true;
        order.push(LogicalQubit(next as u32));
        for &(nb, w) in &adj[next] {
            if !placed[nb] {
                affinity[nb] += w;
            }
        }
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn row_major_binds_ascending_row_major_slots() {
        let c = Circuit::new(5);
        let placed = RowMajor.place(&c, 2, 3);
        assert_eq!(
            placed,
            vec![
                (LogicalQubit(0), Slot::new(0, 0)),
                (LogicalQubit(1), Slot::new(0, 1)),
                (LogicalQubit(2), Slot::new(0, 2)),
                (LogicalQubit(3), Slot::new(1, 0)),
                (LogicalQubit(4), Slot::new(1, 1)),
            ]
        );
    }

    #[test]
    fn interaction_aware_returns_distinct_in_range_slots() {
        let mut c = Circuit::new(6);
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(5)))
            .unwrap();
        c.push(LogicalOp::cnot(LogicalQubit(5), LogicalQubit(1)))
            .unwrap();
        let (dn, dm) = (2, 3);
        let placed = InteractionAware.place(&c, dn, dm);

        assert_eq!(placed.len(), 6);
        let qubits: HashSet<u32> = placed.iter().map(|(q, _)| q.0).collect();
        assert_eq!(qubits, (0..6).collect());
        let slots: HashSet<Slot> = placed.iter().map(|(_, s)| *s).collect();
        assert_eq!(slots.len(), 6, "every qubit lands on a distinct slot");
        for (_, s) in &placed {
            assert!(s.row >= 0 && (s.row as u32) < dn);
            assert!(s.col >= 0 && (s.col as u32) < dm);
        }
    }

    #[test]
    fn interaction_aware_keeps_a_cnot_pair_adjacent() {
        // q0 and q3 interact; nothing else does. They should land in consecutive
        // row-major slots rather than the rows apart row-major would give them.
        let mut c = Circuit::new(4);
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(3)))
            .unwrap();
        let placed: HashMap<u32, Slot> = InteractionAware
            .place(&c, 2, 2)
            .into_iter()
            .map(|(q, s)| (q.0, s))
            .collect();
        let (a, b) = (placed[&0], placed[&3]);
        let manhattan = (a.row - b.row).abs() + (a.col - b.col).abs();
        assert_eq!(manhattan, 1, "interacting qubits placed adjacently");
    }

    #[test]
    fn moat_places_on_a_stride_lattice_with_free_neighbours() {
        let c = Circuit::new(16);
        let placed = MoatPlacement { stride: 2 }.place(&c, 7, 7);
        let slots: HashSet<Slot> = placed.iter().map(|(_, s)| *s).collect();
        assert_eq!(slots.len(), 16, "every qubit on a distinct slot");
        // No two patches share a 4-neighbourhood, so each has free orthogonal cells.
        for (i, (_, a)) in placed.iter().enumerate() {
            for (_, b) in &placed[i + 1..] {
                assert!((a.row - b.row).abs() + (a.col - b.col).abs() >= 2);
            }
        }
    }

    #[test]
    fn interaction_spread_places_distinct_and_keeps_a_pair_close() {
        // q0 and q5 interact; nothing else does. On the spaced lattice they should
        // land on nearby cells, and every qubit gets a distinct in-range slot.
        let mut c = Circuit::new(9);
        for _ in 0..4 {
            c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(5)))
                .unwrap();
        }
        let placed = InteractionSpread.place(&c, 7, 7);
        assert_eq!(placed.len(), 9);
        let slots: HashSet<Slot> = placed.iter().map(|(_, s)| *s).collect();
        assert_eq!(slots.len(), 9, "distinct slots");
        assert!(placed
            .iter()
            .all(|(_, s)| s.row >= 0 && (s.row as u32) < 7 && s.col >= 0 && (s.col as u32) < 7));
        let pos: std::collections::HashMap<u32, Slot> =
            placed.iter().map(|(q, s)| (q.0, *s)).collect();
        let (a, b) = (pos[&0], pos[&5]);
        let dist = (a.row - b.row).abs() + (a.col - b.col).abs();
        assert!(
            dist <= 4,
            "interacting qubits land near each other (got {dist})"
        );
    }

    #[test]
    fn free_lanes_are_evenly_spaced_without_collision() {
        // 3 lanes in 8 lines land spread out, none doubled up.
        let lanes = free_lanes(8, 3);
        assert_eq!(lanes.iter().filter(|&&l| l).count(), 3);
    }

    #[test]
    fn compact_core_caps_the_inter_slot_gap_on_a_large_region() {
        // 16 qubits (4 per side) on a 64x64 region. The spread placements would
        // scatter them across the whole grid; the compact core caps the stride at
        // STRIDE_CAP, so the lattice spans (4 - 1) * 3 + 1 = 10 cells per side and
        // sits in one corner — the rest of the region stays free.
        let c = Circuit::new(16);
        let placed = CompactCorePlacement.place(&c, 64, 64);
        assert_eq!(placed.len(), 16);
        let slots: HashSet<Slot> = placed.iter().map(|(_, s)| *s).collect();
        assert_eq!(slots.len(), 16, "distinct slots");
        let max_row = placed.iter().map(|(_, s)| s.row).max().unwrap();
        let max_col = placed.iter().map(|(_, s)| s.col).max().unwrap();
        assert_eq!(max_row, 9, "core stays compact: 4 rows at stride 3");
        assert_eq!(max_col, 9, "core stays compact: 4 cols at stride 3");
        // Every qubit is within two cells of its lattice neighbour — gap <= 2.
        let mut rows: Vec<i32> = placed.iter().map(|(_, s)| s.row).collect();
        rows.sort_unstable();
        rows.dedup();
        for w in rows.windows(2) {
            assert!(w[1] - w[0] <= STRIDE_CAP as i32);
        }
    }

    #[test]
    fn compact_core_packs_tight_when_the_region_is_matched() {
        // 9 qubits on a 3x3 region: no room to space, so the core is the packed
        // stride-1 grid — the cap only bites when the region affords more room.
        let c = Circuit::new(9);
        let placed = CompactCorePlacement.place(&c, 3, 3);
        let slots: HashSet<Slot> = placed.iter().map(|(_, s)| *s).collect();
        assert_eq!(slots.len(), 9);
        let max_row = placed.iter().map(|(_, s)| s.row).max().unwrap();
        let max_col = placed.iter().map(|(_, s)| s.col).max().unwrap();
        assert_eq!((max_row, max_col), (2, 2), "packed into the full region");
    }

    #[test]
    fn density_places_every_qubit_on_a_distinct_in_range_slot() {
        let mut c = Circuit::new(9);
        // q0 is the busiest patch; the rest are idle.
        for t in 1..9 {
            c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(t)))
                .unwrap();
        }
        let placed = DensityPlacement.place(&c, 7, 7);
        assert_eq!(placed.len(), 9);
        let qubits: HashSet<u32> = placed.iter().map(|(q, _)| q.0).collect();
        assert_eq!(qubits, (0..9).collect());
        let slots: HashSet<Slot> = placed.iter().map(|(_, s)| *s).collect();
        assert_eq!(slots.len(), 9, "distinct slots");
        assert!(placed
            .iter()
            .all(|(_, s)| s.row >= 0 && (s.row as u32) < 7 && s.col >= 0 && (s.col as u32) < 7));
    }
}
