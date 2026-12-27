//! The reconfigurer: when the standing configuration serves no ready gate,
//! reshape to one that does.
//!
//! [`reconfigure`] is the policy — solve a configuration whose corridor serves
//! the most critical blocked merge, then greedily pin as many further ready
//! gates into the same solve as stay feasible, so one reshape unsticks a batch
//! rather than a single gate. Every candidate configuration is **verified** by
//! routing the primary gate on it before it is returned: pin feasibility alone
//! does not imply a routable corridor (a same-side pinning of like-oriented
//! boundaries can solve yet leave only a straight strip, which a Z-against-X
//! merge cannot use), and an unverified reshape that fails to unstick its gate
//! would deadlock the serve loop. Under the policy sit the two mechanisms: the
//! two-array **solver** that turns edge pins into a feasible configuration,
//! and the **move planner** ([`plan_reconfigure`]) that turns the resulting
//! position change into collision-free [`PhysicalOp::Reconfigure`] moves. It
//! works on clones of the grid and returns the next grid plus the moves; the
//! caller commits both.

use std::collections::{BTreeSet, HashMap};

use smallvec::{smallvec, SmallVec};

use crate::compile::error::CompileError;
use crate::compile::frontier::Frontier;
use crate::compile::geometry::{
    mirror_qubit, side_cell, side_options, x_pair, z_pair, Cell, EdgePair, Frame, Side, Slot,
};
use crate::compile::grid::SlideGrid;
use crate::compile::machine::Machine;
use crate::ir::logical::LogicalOp;
use crate::ir::physical::{moves_collide, Direction, PhysicalOp, PhysicalQubit};
use crate::twoarray::{apply_pins, can_add, feasible, solve, Pin, TargetArray, UNKNOWN};

/// A reshape: the configuration to move to, and the ops that realize it
/// (`Reconfigure` ticks, plus a trailing `Rotate` when an operand's boundary
/// orientation had to turn).
pub struct Reshape {
    pub grid: SlideGrid,
    pub moves: Vec<PhysicalOp>,
}

/// Reshape to serve the (fully stuck) frontier: open a corridor for the most
/// critical blocked merge, batching in whatever further ready gates fit the
/// same configuration. Returns the next grid + the moves, or `None` if no
/// configuration serves any frontier gate.
///
/// For a CNOT whose operands' required boundaries share an edge-pair
/// orientation (differing rotations), the two-array corridor cannot always
/// host the merge — most acutely with both operands on one row or column. The
/// fallback rotates one operand (a [`PhysicalOp::Rotate`] appended to the
/// reshape, through a corridor cell of the new configuration), making the
/// boundaries perpendicular; the returned grid carries the flipped rotation,
/// so the next tick routes the merge in place.
pub fn reconfigure(
    machine: &Machine,
    frontier: &Frontier,
) -> Result<Option<Reshape>, CompileError> {
    let grid = machine.grid();
    let frame = grid.frame();
    let order = frontier.by_criticality();
    for &node in &order {
        if demand_of(grid, frontier.op(node)).is_none() {
            continue; // locals never stall
        }
        if let Some(reshape) = open_for(grid, None, frame, frontier, &order, node)? {
            return Ok(Some(reshape));
        }
        if let LogicalOp::Cnot { control, target } = frontier.op(node) {
            for slot in [grid.slot_of(target), grid.slot_of(control)] {
                let mut flipped = grid.clone();
                flipped.flip_rotation(slot);
                if let Some(reshape) =
                    open_for(&flipped, Some(slot), frame, frontier, &order, node)?
                {
                    return Ok(Some(reshape));
                }
            }
        }
    }
    Ok(None)
}

/// One merge's corridor demand: for each operand, the edge pair its merge
/// boundary lives on. A CNOT demands the control's Z pair and the target's X
/// pair; a T/S demands the target's Z pair.
struct MergeDemand {
    qubits: SmallVec<[Slot; 2]>,
    pairs: SmallVec<[EdgePair; 2]>,
}

/// The corridor demand of a ready gate under `grid`'s rotations, or `None` for
/// corridor-free locals.
fn demand_of(grid: &SlideGrid, op: LogicalOp) -> Option<MergeDemand> {
    match op {
        LogicalOp::Cnot { control, target } => {
            let (a, b) = (grid.slot_of(control), grid.slot_of(target));
            Some(MergeDemand {
                qubits: smallvec![a, b],
                pairs: smallvec![z_pair(grid.rotation_of(a)), x_pair(grid.rotation_of(b))],
            })
        }
        LogicalOp::T { qubit, .. } | LogicalOp::S { qubit, .. } => {
            let a = grid.slot_of(qubit);
            Some(MergeDemand {
                qubits: smallvec![a],
                pairs: smallvec![z_pair(grid.rotation_of(a))],
            })
        }
        _ => None,
    }
}

/// Whether `grid`'s standing configuration routes `node` right now.
fn serves(grid: &SlideGrid, frontier: &Frontier, node: usize) -> bool {
    let none = rustc_hash::FxHashSet::default();
    match frontier.op(node) {
        LogicalOp::Cnot { control, target } => grid
            .route_merge(grid.slot_of(control), grid.slot_of(target), &none)
            .is_some(),
        LogicalOp::T { qubit, .. } | LogicalOp::S { qubit, .. } => !grid
            .ancilla_candidates(grid.slot_of(qubit), &none, 1)
            .is_empty(),
        _ => true,
    }
}

/// Solve a verified configuration of `base` that serves `primary`, batching
/// further ready gates from `order` into the same solve where they fit. `base`
/// already carries the rotation flip when `rotated` is set; the emitted moves
/// then end with the [`PhysicalOp::Rotate`] realizing it.
///
/// Every accepted configuration is verified by routing: the primary gate must
/// route on the candidate grid (otherwise the next combo/frame is tried), and
/// a batched gate is only kept if the grown configuration still routes both.
fn open_for(
    base: &SlideGrid,
    rotated: Option<Slot>,
    frame: Frame,
    frontier: &Frontier,
    order: &[usize],
    primary: usize,
) -> Result<Option<Reshape>, CompileError> {
    let demand = demand_of(base, frontier.op(primary)).expect("caller filtered locals");
    let (n, m) = (base.n() as i32, base.m() as i32);
    let base1 = vec![UNKNOWN; n as usize];
    let base2 = vec![UNKNOWN; m as usize];
    // Lookahead selection: instead of committing to the first configuration
    // that serves the primary, score every feasible candidate by how many
    // ready gates it can serve and pick the best (ties: fewer moved patches,
    // then enumeration order). Cuts reshape counts by up to 4x in the
    // corridor-starved regime for a handful of extra solves per reshape.
    // RUSHHOUR_NO_LOOKAHEAD commits to the first configuration that serves the
    // primary gate -- no batching, no candidate scoring. This is the ablation
    // switch that measures what lookahead selection buys: reshapes still
    // happen, but each one serves a single gate.
    let no_lookahead = std::env::var("RUSHHOUR_NO_LOOKAHEAD").is_ok();
    let mut chosen: Option<(usize, usize, usize, SlideGrid)> = None; // (-score, movers, index) min-keyed
    let mut index = 0usize;
    'search: for mirrored in [false, true] {
        for pins in pin_combos(&demand, m, mirrored, &base1, &base2, &[]) {
            let Some(trial) = configured(base, n, m, &pins, mirrored) else {
                continue;
            };
            if !serves(&trial, frontier, primary) {
                continue;
            }
            if no_lookahead {
                chosen = Some((0, 0, 0, trial));
                break 'search;
            }
            // Batch: grow the pin set with further ready gates, keeping every
            // grown configuration verified for the primary and the newcomer.
            let mut all_pins = pins.clone();
            let mut best = trial;
            for &other in order {
                if other == primary {
                    continue;
                }
                let Some(d) = demand_of(base, frontier.op(other)) else {
                    continue;
                };
                for combo in pin_combos(&d, m, mirrored, &base1, &base2, &all_pins) {
                    let mut grown = all_pins.clone();
                    grown.extend_from_slice(&combo);
                    let Some(candidate) = configured(base, n, m, &grown, mirrored) else {
                        continue;
                    };
                    if serves(&candidate, frontier, primary) && serves(&candidate, frontier, other)
                    {
                        all_pins = grown;
                        best = candidate;
                        break;
                    }
                }
            }
            let score = order
                .iter()
                .take(SCORE_CAP)
                .filter(|&&node| serves(&best, frontier, node))
                .count();
            let movers = base
                .real_positions()
                .iter()
                .filter(|(slot, cell)| best.cell_of(**slot) != **cell)
                .count();
            let key = (usize::MAX - score, movers, index);
            index += 1;
            if chosen.as_ref().is_none_or(|c| key < (c.0, c.1, c.2)) {
                chosen = Some((key.0, key.1, key.2, best));
            }
        }
    }
    let Some((_, _, _, best)) = chosen else {
        return Ok(None);
    };
    let mut moves = plan_reconfigure(&base.real_positions(), &best.real_positions(), frame)?;
    if let Some(slot) = rotated {
        let cell = best.cell_of(slot);
        let free = best.routing_free();
        // The merge demand pinned the rotated slot's face to the corridor, so
        // a free neighbour exists in the solved configuration.
        let Some(via) = [Side::N, Side::S, Side::W, Side::E]
            .into_iter()
            .map(|s| side_cell(cell, s))
            .filter(|c| free.contains(c))
            .min()
        else {
            return Ok(None);
        };
        moves.push(PhysicalOp::Rotate {
            patch: frame.patch(cell),
            via: frame.patch(via),
        });
    }
    Ok(Some(Reshape { grid: best, moves }))
}

/// How many top-criticality ready gates a candidate configuration is scored
/// against during lookahead selection.
const SCORE_CAP: usize = 32;

/// The feasible pin combinations serving `demand` in the (possibly mirrored)
/// frame, each compatible with the `existing` pins — in per-qubit
/// nearer-side-first order, so earlier combos tend to shorter corridors.
fn pin_combos(
    demand: &MergeDemand,
    m: i32,
    mirrored: bool,
    base1: &[i32],
    base2: &[i32],
    existing: &[Pin],
) -> Vec<Vec<Pin>> {
    let qs: Vec<Slot> = demand
        .qubits
        .iter()
        .map(|&q| if mirrored { mirror_qubit(q, m) } else { q })
        .collect();
    let per_qubit: Vec<Vec<(Side, Pin)>> = (0..qs.len())
        .map(|i| {
            let partner = if qs.len() == 2 { qs[1 - i] } else { qs[i] };
            side_options(qs[i], partner, demand.pairs[i])
        })
        .collect();
    cartesian(&per_qubit)
        .into_iter()
        .map(|combo| combo.into_iter().map(|(_, p)| p).collect::<Vec<Pin>>())
        .filter(|pins| {
            if existing.is_empty() {
                feasible(base1, base2, pins, false)
            } else {
                can_add(base1, base2, existing, pins, false)
            }
        })
        .collect()
}

/// Solve `pins` into a full configuration and return `base` re-embedded on it,
/// or `None` if the solver refuses.
///
/// Reshapes should move as little as possible: every relocated patch is a
/// motion tick and disturbs corridors later gates rely on. So the solve is
/// seeded from the standing completion in tiers — first everything held fixed
/// except the pinned entries, then one array at a time released, and only as a
/// last resort the unconstrained solve the pins alone admit. The first tier
/// that solves wins.
fn configured(base: &SlideGrid, n: i32, m: i32, pins: &[Pin], mirrored: bool) -> Option<SlideGrid> {
    let unknown1 = vec![UNKNOWN; n as usize];
    let unknown2 = vec![UNKNOWN; m as usize];
    let mut seeds: Vec<(Vec<i32>, Vec<i32>)> = Vec::new();
    let (current, current_mirrored) = base.completion();
    if current_mirrored == mirrored {
        let a = relaxed(&current.a, pins, TargetArray::A);
        let b = relaxed(&current.b, pins, TargetArray::B);
        seeds.push((a.clone(), b.clone()));
        seeds.push((a, unknown2.clone()));
        seeds.push((unknown1.clone(), b));
    }
    seeds.push((unknown1, unknown2));
    for (seed1, seed2) in seeds {
        let Some((arr1, arr2)) = apply_pins(&seed1, &seed2, pins) else {
            continue;
        };
        let Some(completion) = solve(&arr1, &arr2, false) else {
            continue;
        };
        let mut grid = base.clone();
        grid.apply_config(completion, mirrored);
        return Some(grid);
    }
    None
}

/// `arr` with the entries `pins` targets in `which` released to `UNKNOWN`, so
/// the pins can take their values without conflicting with the standing ones.
fn relaxed(arr: &[i32], pins: &[Pin], which: TargetArray) -> Vec<i32> {
    let mut out = arr.to_vec();
    for pin in pins {
        if pin.array == which && pin.index < out.len() {
            out[pin.index] = UNKNOWN;
        }
    }
    out
}

fn cartesian<T: Clone>(per_qubit: &[Vec<T>]) -> Vec<Vec<T>> {
    let mut out: Vec<Vec<T>> = vec![vec![]];
    for col in per_qubit {
        let mut next: Vec<Vec<T>> = Vec::with_capacity(out.len() * col.len());
        for prefix in &out {
            for item in col {
                let mut row = prefix.clone();
                row.push(item.clone());
                next.push(row);
            }
        }
        out = next;
    }
    out
}

// ----------------------------- move planner -----------------------------

/// A `(dr, dc)` move delta in geometry coordinates.
type Delta = (i32, i32);

/// Convert a unit geometry delta to a [`Direction`].
///
/// Geometry uses `(row, col)` with row growing south; IR uses `(x, y)` with
/// `+y` north. A delta `(dr, dc)` corresponds to `(dx, dy) = (dc, -dr)`.
fn delta_to_direction(delta: Delta) -> Option<Direction> {
    match (delta.1, -delta.0) {
        (0, 1) => Some(Direction::N),
        (0, -1) => Some(Direction::S),
        (1, 0) => Some(Direction::E),
        (-1, 0) => Some(Direction::W),
        (1, 1) => Some(Direction::Ne),
        (-1, 1) => Some(Direction::Nw),
        (1, -1) => Some(Direction::Se),
        (-1, -1) => Some(Direction::Sw),
        _ => None,
    }
}

/// Realize a reshape: the [`PhysicalOp::Reconfigure`] ticks that move every slot
/// from its `current` cell to its `target` cell.
///
/// A slide shifts each slot by at most one cell per axis, so every move is a
/// single unit step. Each tick holds the steps that can sweep simultaneously
/// without colliding (per [`pack_tick`]); a slide always admits such a schedule,
/// so a tick that can move nothing while moves remain is a genuine deadlock.
fn plan_reconfigure(
    current: &HashMap<Slot, Cell>,
    target: &HashMap<Slot, Cell>,
    frame: Frame,
) -> Result<Vec<PhysicalOp>, CompileError> {
    let mut cur: HashMap<Slot, Cell> = current.clone();
    let mut occupied: HashMap<Cell, Slot> = cur.iter().map(|(q, c)| (*c, *q)).collect();
    let mut pending: HashMap<Slot, Delta> = HashMap::new();
    for (q, &cell) in current {
        let tgt = target.get(q).copied().ok_or_else(|| {
            CompileError::internal(format!("plan_reconfigure: target missing for qubit {q:?}"))
        })?;
        let delta = (tgt.row - cell.row, tgt.col - cell.col);
        if delta != (0, 0) {
            pending.insert(*q, delta);
        }
    }

    let mut ticks: Vec<PhysicalOp> = Vec::new();
    while !pending.is_empty() {
        let tick = pack_tick(&pending, &cur, &occupied);
        if tick.is_empty() {
            let mut stuck: Vec<(Slot, Delta)> = pending.iter().map(|(q, d)| (*q, *d)).collect();
            stuck.sort_by_key(|(q, _)| *q);
            stuck.truncate(5);
            return Err(CompileError::internal(format!(
                "reconfiguration deadlock; stuck movers: {stuck:?}"
            )));
        }
        let mut moves: BTreeSet<(PhysicalQubit, Direction)> = BTreeSet::new();
        for (q, delta) in &tick {
            let dir = delta_to_direction(*delta).ok_or_else(|| {
                CompileError::internal(format!(
                    "plan_reconfigure: non-unit delta {delta:?} for qubit {q:?}"
                ))
            })?;
            moves.insert((frame.patch(cur[q]), dir));
        }
        ticks.push(PhysicalOp::Reconfigure { moves });
        for q in tick.keys() {
            occupied.remove(&cur[q]);
        }
        for (q, delta) in tick {
            let new_cell = Cell::new(cur[&q].row + delta.0, cur[&q].col + delta.1);
            cur.insert(q, new_cell);
            occupied.insert(new_cell, q);
            pending.remove(&q);
        }
    }
    Ok(ticks)
}

/// Greedily collect, to a fixpoint, the pending moves that can sweep together
/// this tick — each step safe against the others chosen and the patches staying
/// put.
fn pack_tick(
    pending: &HashMap<Slot, Delta>,
    cur: &HashMap<Slot, Cell>,
    occupied: &HashMap<Cell, Slot>,
) -> HashMap<Slot, Delta> {
    let mut tick: HashMap<Slot, Delta> = HashMap::new();
    let mut changed = true;
    while changed {
        changed = false;
        for (&q, &step) in pending {
            if tick.contains_key(&q) {
                continue;
            }
            if step_safe(q, step, &tick, cur, occupied) {
                tick.insert(q, step);
                changed = true;
            }
        }
    }
    tick
}

/// Whether moving `q` by `step` collides with a move already in the tick or
/// sweeps over a neighbouring patch that is staying put.
fn step_safe(
    q: Slot,
    step: Delta,
    tick: &HashMap<Slot, Delta>,
    cur: &HashMap<Slot, Cell>,
    occupied: &HashMap<Cell, Slot>,
) -> bool {
    let p = cur[&q];
    let p_xy = (p.row, p.col);
    for (other, &other_step) in tick {
        let op = cur[other];
        if moves_collide(p_xy, step, (op.row, op.col), other_step) {
            return false;
        }
    }
    for dr in -1..=1 {
        for dc in -1..=1 {
            let cell = Cell::new(p.row + dr, p.col + dc);
            if let Some(&occupant) = occupied.get(&cell) {
                if occupant != q
                    && !tick.contains_key(&occupant)
                    && moves_collide(p_xy, step, (cell.row, cell.col), (0, 0))
                {
                    return false;
                }
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::compile::geometry::positions;
    use crate::ir::logical::LogicalQubit;
    use crate::ir::physical::Rotation;
    use crate::ir::state::LatticeState;
    use crate::twoarray::verify;

    fn c(row: i32, col: i32) -> Cell {
        Cell::new(row, col)
    }
    fn s(row: i32, col: i32) -> Slot {
        Slot::new(row, col)
    }
    fn place(pairs: &[(Slot, Cell)]) -> HashMap<Slot, Cell> {
        pairs.iter().copied().collect()
    }

    #[test]
    fn no_movement_no_ticks() {
        let cur = place(&[(s(0, 0), c(0, 0)), (s(0, 1), c(0, 1))]);
        assert!(plan_reconfigure(&cur, &cur, Frame::new(2))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn single_cardinal_move_one_tick() {
        let cur = place(&[(s(0, 0), c(0, 0))]);
        let tgt = place(&[(s(0, 0), c(0, 1))]);
        let ticks = plan_reconfigure(&cur, &tgt, Frame::new(2)).unwrap();
        assert_eq!(ticks.len(), 1);
        match &ticks[0] {
            PhysicalOp::Reconfigure { moves } => {
                assert_eq!(moves.len(), 1);
                assert!(moves.iter().any(|(_, d)| matches!(d, Direction::E)));
            }
            _ => panic!("expected Reconfigure"),
        }
    }

    #[test]
    fn unrealizable_swap_errors() {
        // Two slots trying to trade cells can't slide simultaneously without one
        // sweeping over the other; a slide never asks for a permutation.
        let cur = place(&[(s(0, 0), c(0, 0)), (s(0, 1), c(1, 1))]);
        let tgt = place(&[(s(0, 0), c(1, 1)), (s(0, 1), c(0, 0))]);
        assert!(plan_reconfigure(&cur, &tgt, Frame::new(3)).is_err());
    }

    #[test]
    fn parallel_movers_pack_into_one_tick() {
        let cur = place(&[(s(0, 0), c(0, 0)), (s(0, 1), c(1, 0))]);
        let tgt = place(&[(s(0, 0), c(0, 1)), (s(0, 1), c(1, 1))]);
        let ticks = plan_reconfigure(&cur, &tgt, Frame::new(3)).unwrap();
        assert_eq!(ticks.len(), 1);
        match &ticks[0] {
            PhysicalOp::Reconfigure { moves } => assert_eq!(moves.len(), 2),
            _ => panic!(),
        }
    }

    /// All valid two-array configurations of an `n x m` slot grid, as `(a, b)`
    /// pairs accepted by [`verify`].
    fn valid_configs(n: usize, m: usize) -> Vec<(Vec<i32>, Vec<i32>)> {
        fn seqs(len: usize, hi: i32) -> Vec<Vec<i32>> {
            let mut out = vec![vec![]];
            for _ in 0..len {
                out = out
                    .iter()
                    .flat_map(|p| {
                        (0..=hi).map(move |v| {
                            let mut r = p.clone();
                            r.push(v);
                            r
                        })
                    })
                    .collect();
            }
            out
        }
        let aas = seqs(n, m as i32);
        let bbs = seqs(m, n as i32);
        aas.iter()
            .flat_map(|a| bbs.iter().map(move |b| (a.clone(), b.clone())))
            .filter(|(a, b)| verify(a, b, a, b, false))
            .collect()
    }

    /// Every reshape between two valid two-array configurations realizes on the
    /// lattice: the planned moves replay without error on the exact
    /// `(m+1) x (n+1)` lattice the compiler uses, landing every qubit on target.
    /// Checked exhaustively over all config pairs up to 3x3.
    #[test]
    fn every_slide_reshape_realizes() {
        for (n, m) in [(2usize, 2usize), (2, 3), (3, 3)] {
            let cfgs = valid_configs(n, m);
            let frame = Frame::new(n as i32);
            let id = |q: Slot| LogicalQubit((q.row * m as i32 + q.col) as u32);
            for (aa, ba) in &cfgs {
                let posa = positions(aa, ba);
                for (ab, bb) in &cfgs {
                    let posb = positions(ab, bb);
                    let mut st = LatticeState::new(m + 1, n + 1).unwrap();
                    for (&q, &cell) in &posa {
                        st.apply(&PhysicalOp::Alloc {
                            qubit: id(q),
                            patch: frame.patch(cell),
                            rotation: Rotation::Xz,
                        })
                        .unwrap();
                    }
                    let tag = format!("{aa:?}/{ba:?} -> {ab:?}/{bb:?}");
                    let ops = plan_reconfigure(&posa, &posb, frame)
                        .unwrap_or_else(|e| panic!("no reconfiguration for {tag}: {e:?}"));
                    for op in &ops {
                        st.apply(op)
                            .unwrap_or_else(|e| panic!("invalid move for {tag}: {e:?} op={op:?}"));
                    }
                    for (&q, &cell) in &posb {
                        assert_eq!(
                            st.qubit_at(frame.patch(cell)),
                            Some(id(q)),
                            "qubit landed off target for {tag}"
                        );
                    }
                }
            }
        }
    }

    /// Every reshape between two valid two-array configurations lowers to a
    /// SINGLE round of collision-free parallel slides: `plan_reconfigure`
    /// emits exactly one `Reconfigure` tick whenever anything moves (and none
    /// when the configurations coincide). Checked exhaustively over all
    /// ordered configuration pairs up to 5x5 — no pair forces the greedy
    /// packer to defer a mover, i.e. the jointly monotone position fields of
    /// two valid configurations never produce unit steps whose swept squares
    /// collide (neither mover-vs-mover nor mover-vs-stationary).
    #[test]
    fn every_slide_reshape_packs_into_one_tick() {
        for (n, m) in [(2usize, 2usize), (2, 3), (3, 3), (4, 4), (5, 5)] {
            let cfgs = valid_configs(n, m);
            let frame = Frame::new(n as i32);
            let poss: Vec<HashMap<Slot, Cell>> =
                cfgs.iter().map(|(a, b)| positions(a, b)).collect();
            let mut hist: BTreeMap<usize, usize> = BTreeMap::new();
            for (i, posa) in poss.iter().enumerate() {
                for (j, posb) in poss.iter().enumerate() {
                    let ticks = plan_reconfigure(posa, posb, frame)
                        .unwrap_or_else(|e| {
                            panic!(
                                "deadlock {:?}/{:?} -> {:?}/{:?}: {e:?}",
                                cfgs[i].0, cfgs[i].1, cfgs[j].0, cfgs[j].1
                            )
                        })
                        .len();
                    *hist.entry(ticks).or_default() += 1;
                    assert_eq!(
                        ticks,
                        usize::from(posa != posb),
                        "reshape {:?}/{:?} -> {:?}/{:?} did not pack into one tick",
                        cfgs[i].0,
                        cfgs[i].1,
                        cfgs[j].0,
                        cfgs[j].1
                    );
                }
            }
            println!(
                "{n}x{m}: {} configs, {} ordered pairs, tick histogram {:?}",
                cfgs.len(),
                cfgs.len() * cfgs.len(),
                hist
            );
        }
    }
}
