//! Search the data-region rectangle that best compiles a circuit onto a fixed
//! logical `n x m` grid.
//!
//! The region is chosen top-down: a `data_n x data_m` rectangle within
//! `(n-1) x (m-1)`, even-filled with qubits ([`EvenPlacement`]). The rectangle
//! *size* is the dial — compact packs the qubits, the full grid spreads them with
//! wide corridors. Footprint and timespan trade off along that axis, so the best
//! rectangle for a given objective sits somewhere between.
//!
//! [`fit_logical`] sweeps each dimension geometrically and tries their product, so
//! the cost is `O(log(n) * log(m))` — the grid's *area* never enters, and the two
//! axes move independently, so an elongated grid (e.g. `4 x m` with `m >> 4`, where
//! only the long axis is a real dial) is swept correctly without an aspect
//! assumption. It scores each sample with [`evaluate`] and returns them all; the
//! curve is not assumed unimodal, so the whole span is sampled rather than
//! descended. [`argmin`] reads off the best for any objective.

use std::ops::RangeInclusive;

use rayon::prelude::*;

use crate::arch::{derive_logical, PhysicalArch};
use crate::compile::{Arch, EvenPlacement, Pipeline, PlacementPass, Rect, StrategyKind};
use crate::eval::{evaluate, lattice_extent, Evaluation};
use crate::ir::circuit::Circuit;
use crate::ir::physical::PhysicalOp;
use crate::ir::state::Rigor;
use crate::ler::NoiseParams;

/// Geometric step between sampled sizes along each dimension. Smaller = finer
/// sweep, more compiles. Each axis yields `~log_STEP(side)` samples.
const DIM_STEP: f64 = 1.4;

/// Cap on the swept data-rectangle area, as a multiple of the qubit count. A
/// rectangle must hold the qubits (`area >= q`) and is swept up to `area <=
/// MAX_RECT_AREA_FACTOR * q`. Every measured space-time and t_success optimum sits
/// below ~16·q area, so this drops only never-optimal sparse layouts — but it is
/// what stops a big chip's grid (e.g. 256×256 at low `d`) from compiling a small
/// circuit on tens of thousands of patches, the dominant sweep cost.
const MAX_RECT_AREA_FACTOR: u32 = 32;

/// One sampled data rectangle and its evaluation. Carries the *scorecard*, not the
/// compiled program — a sweep holds hundreds of these, so the ops are dropped after
/// scoring. Recover the actual program for a chosen `Fit` with [`Fit::compile`]
/// (deterministic, so it reproduces exactly the program that was scored).
///
/// `eval.volume`, `eval.space`, and `eval.time` are distance-free; the
/// distance-dependent fields use the `(d, noise)` it was scored with.
#[derive(Debug, Clone)]
pub struct Fit {
    pub data_n: u32,
    pub data_m: u32,
    pub eval: Evaluation,
}

impl Fit {
    /// Recompile this layout's physical program — the actual `ops` behind the score,
    /// ready to certify, save, or visualize. `None` if the rectangle no longer
    /// compiles (it will, for any `Fit` a sweep returned).
    pub fn compile(&self, circuit: &Circuit) -> Option<Vec<PhysicalOp>> {
        compile_rect(circuit, self.data_n, self.data_m)
    }
}

/// Compile the exact `data_n x data_m` rectangle under a free (grid-independent)
/// target, even-filled — the program the sweep scores and [`Fit::compile`] recovers.
/// It depends only on the rectangle and circuit, not on any distance, so it can be
/// scored at every distance whose grid admits it.
///
/// A free target does not let routing roam: the router is bounded by the `Machine`,
/// which is sized to `(data_n, data_m)` from the floorplan — not by the
/// architecture — and the final replay rejects any op outside `(data_n+1,
/// data_m+1)`. So a rectangle too cramped to route the parallel merges fails to
/// compile (returns `None`, dropped from the sweep) rather than overrunning its
/// footprint; the bounding box always equals the chosen rectangle plus its corridor.
pub fn compile_rect(circuit: &Circuit, data_n: u32, data_m: u32) -> Option<Vec<PhysicalOp>> {
    compile_rect_with(circuit, data_n, data_m, Box::new(EvenPlacement), 2.0)
}

/// Like [`compile_rect`] but with a caller-chosen placement pass — for sweeping
/// placement strategies (`EvenPlacement`, `InteractionSpread`, `DensityPlacement`,
/// …) over the same `data_n × data_m` [`Rect`] region — and a caller-chosen
/// cultivation scheduling occupancy `cult_rounds`
/// ([`NoiseParams::cult_occupancy_rounds`]; a distance sweep compiles once per
/// occupancy class).
pub fn compile_rect_with(
    circuit: &Circuit,
    data_n: u32,
    data_m: u32,
    placement: Box<dyn PlacementPass>,
    cult_rounds: f64,
) -> Option<Vec<PhysicalOp>> {
    let (_, ops) = Pipeline {
        arch: Arch::Free,
        layout: Box::new(Rect { data_n, data_m }),
        placement,
        routing: StrategyKind::Greedy.build_with(cult_rounds),
    }
    .compile(circuit)
    .ok()?;
    Some(ops)
}

/// Geometric samples of one dimension from `1` to `hi`, always including `hi`.
fn dim_samples(hi: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let mut x = 1.0f64;
    loop {
        out.push((x.round() as u32).clamp(1, hi));
        if x as u32 >= hi {
            break;
        }
        x = (x * DIM_STEP).min(hi as f64);
    }
    out.push(hi);
    out.sort_unstable();
    out.dedup();
    out
}

/// Every `(data_n, data_m)` rectangle to try: the product of each dimension's
/// geometric samples that can still hold `q` qubits. The axes are swept
/// independently — no shared aspect — so an elongated grid sweeps its long axis
/// fully. Cost is `O(log(grid_n) * log(grid_m))`; the grid area never enters.
/// Free-area headroom per concurrent corridor, in `sqrt(q)` (typical corridor
/// length) units. Sets how much spread a circuit's routing demand earns.
const CORRIDOR_HEADROOM: u32 = 4;

/// Routing-demand area cap: hosting `peak_merge` concurrent corridors of length
/// `~sqrt(q)` needs `~peak_merge*sqrt(q)` free cells; past that, wider corridors
/// don't shorten the schedule (it goes reaction-limited). Clamped to
/// `[3*q, MAX_RECT_AREA_FACTOR*q]`. This is the *initial* cap for an adaptive
/// sweep — extend to [`max_area_cap`] for circuits whose frontier hasn't flattened.
pub fn demand_area_cap(q: u32, peak_merge: u32) -> u32 {
    let sqrt_q = (q as f64).sqrt().ceil().max(1.0) as u32;
    q.saturating_add(CORRIDOR_HEADROOM * peak_merge * sqrt_q)
        .clamp(3 * q, MAX_RECT_AREA_FACTOR.saturating_mul(q))
        .max(q + 1)
}

/// The absolute spread ceiling, `MAX_RECT_AREA_FACTOR*q` — where even a fully
/// parallel circuit's frontier has flattened.
pub fn max_area_cap(q: u32) -> u32 {
    MAX_RECT_AREA_FACTOR.saturating_mul(q).max(q + 1)
}

/// A **reduced** chip-free rectangle basis for the footprint frontier, with area
/// in `[q, area_cap]`: the two shape families that span it, rather than the full
/// aspect-ratio product.
///
/// - **Square-ish** (`n == m`): a geometric footprint ladder from `~sqrt(q)`.
/// - **Stretched**: a short side of `3..=10` rows with the long side on a coarse
///   geometric ladder — the thin layouts that suit linear-connectivity circuits.
///
/// The medium-aspect rectangles it drops are almost always dominated by a squarer
/// or more-stretched one at the same area. Pass [`demand_area_cap`] for the cap,
/// widen toward [`max_area_cap`] adaptively where the frontier is still improving.
pub fn circuit_rectangles(q: u32, area_cap: u32) -> Vec<(u32, u32)> {
    let area_cap = area_cap.max(q + 1);
    let sqrt_q = (q as f64).sqrt().ceil().max(1.0) as u32;

    let mut out: Vec<(u32, u32)> = Vec::new();

    // Square-ish footprint ladder.
    let sq_hi = (area_cap as f64).sqrt() as u32;
    for k in dim_samples(sq_hi.max(sqrt_q)) {
        if k >= sqrt_q && k * k <= area_cap {
            out.push((k, k));
        }
    }

    // Stretched: short side 2..=10, long side on a coarse (step 1.8) ladder.
    // Two-row regions trade bounding box for the largest corridor budget per
    // data cell, which pays exactly at the tight end of the frontier.
    for n in 2..=10u32 {
        let lo = q.div_ceil(n).max(n + 1); // hold q, and keep it actually stretched
        let hi = area_cap / n;
        let mut m = lo;
        while m <= hi {
            out.push((n, m));
            m = (m as f64 * 1.8) as u32 + 1;
        }
    }

    out.sort_unstable();
    out.dedup();
    out
}

pub fn size_samples(q: u32, grid_n: u32, grid_m: u32) -> Vec<(u32, u32)> {
    let ns = dim_samples(grid_n);
    let ms = dim_samples(grid_m);
    let area_cap = MAX_RECT_AREA_FACTOR.saturating_mul(q);
    let mut out: Vec<(u32, u32)> = ns
        .iter()
        .flat_map(|&dn| ms.iter().map(move |&dm| (dn, dm)))
        .filter(|&(dn, dm)| dn * dm >= q && dn * dm <= area_cap)
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Sweep the data rectangle within a logical `n x m` grid, even-filling each and
/// scoring it with [`evaluate`] at `(d, noise)`. Returns every sampled rectangle
/// (the search trace / front); pick one with [`argmin`] or read the curve directly.
///
/// `d` and `noise` only affect the distance-dependent fields (`ler`, `flasq`,
/// `clock`, `efficiency`); the volume and schedule a caller optimising space-time
/// reads are distance-free, so any valid odd `d` works for those.
pub fn fit_logical(circuit: &Circuit, n: u32, m: u32, d: u32, noise: &NoiseParams) -> Vec<Fit> {
    let (grid_n, grid_m) = (n.saturating_sub(1), m.saturating_sub(1));
    if grid_n < 1 || grid_m < 1 {
        return Vec::new();
    }
    let q = circuit.without_dead_qubits().num_qubits();
    size_samples(q, grid_n, grid_m)
        .into_par_iter()
        .filter_map(|(dn, dm)| {
            let ops = compile_rect(circuit, dn, dm)?;
            let eval = evaluate(circuit, &ops, d, noise, Rigor::Boundary).ok()?;
            Some(Fit {
                data_n: dn,
                data_m: dm,
                eval,
            })
        })
        .collect()
}

/// Co-optimise distance and layout for a physical chip. Each odd `d` in `d_range`
/// carves the chip into a logical patch grid (`derive_logical`) — large at small
/// `d`, small at large `d` — and within that grid the data rectangle is swept as in
/// [`fit_logical`]. The compiled programs are distance-free, so each rectangle is
/// compiled **once** and scored at every `d` whose grid admits it.
///
/// Returns every feasible `(d, rectangle)` operating point (`eval.d` is the
/// distance). [`argmin`] over the result picks the best for any objective — e.g.
/// `|e| e.ler.t_success_s()` for time-to-solution, where the distance sweep
/// genuinely matters.
pub fn fit_physical(
    circuit: &Circuit,
    phys: &PhysicalArch,
    d_range: RangeInclusive<u32>,
    noise: &NoiseParams,
) -> Vec<Fit> {
    let mut start = *d_range.start();
    if start.is_multiple_of(2) {
        start += 1;
    }
    // The logical grid each odd distance carves from the chip.
    let grids: Vec<(u32, u32, u32)> = (start..=*d_range.end())
        .step_by(2)
        .filter_map(|d| derive_logical(phys, d).ok().map(|a| (d, a.n, a.m)))
        .collect();
    // The largest grid (smallest d) bounds the rectangle sweep; smaller grids reuse
    // a subset of the same compiled programs.
    let Some(&(_, max_n, max_m)) = grids.iter().max_by_key(|&&(_, n, m)| n * m) else {
        return Vec::new();
    };
    let (grid_n, grid_m) = (max_n.saturating_sub(1), max_m.saturating_sub(1));
    if grid_n < 1 || grid_m < 1 {
        return Vec::new();
    }
    let q = circuit.without_dead_qubits().num_qubits();

    // One rectangle per task: compile it, score it at every distance whose grid
    // admits it, then drop its op-stream before the next. Peak memory is one program
    // per concurrent task rather than the whole sweep held at once (the latter
    // reaches hundreds of GB on large circuits).
    size_samples(q, grid_n, grid_m)
        .into_par_iter()
        .flat_map_iter(|(dn, dm)| {
            let mut out = Vec::new();
            if let Some(ops) = compile_rect(circuit, dn, dm) {
                for &(d, n, m) in &grids {
                    // data region + its corridor (dn+1, dm+1) must fit the patch grid.
                    if dn < n && dm < m {
                        if let Ok(eval) = evaluate(circuit, &ops, d, noise, Rigor::Boundary) {
                            out.push(Fit {
                                data_n: dn,
                                data_m: dm,
                                eval,
                            });
                        }
                    }
                }
            }
            out
        })
        .collect()
}

/// Fit a circuit across several physical chips that share one `d_range`.
///
/// Like calling [`fit_physical`] once per chip, but a data rectangle is compiled
/// **once** (`compile_rect` is chip- and distance-independent) and each
/// `(rectangle, d)` is `evaluate`d once, then attributed to every chip whose grid
/// admits it. Over an `N`-chip sweep this removes the up-to-`N×` recompilation the
/// per-chip calls incur on shared rectangles — the comparison harness's hot path.
///
/// Returns `(chip_index, Fit)` pairs indexing into `chips`.
pub fn fit_chips(
    circuit: &Circuit,
    chips: &[PhysicalArch],
    d_range: RangeInclusive<u32>,
    noise: &NoiseParams,
) -> Vec<(usize, Fit)> {
    let mut start = *d_range.start();
    if start.is_multiple_of(2) {
        start += 1;
    }
    let ds: Vec<u32> = (start..=*d_range.end()).step_by(2).collect();
    let q = circuit.without_dead_qubits().num_qubits();

    // Per chip: the grid each distance carves, and the rectangle set *that chip*
    // would sweep (`size_samples` of its own largest grid). Attributing a compiled
    // rectangle only to chips that sampled it reproduces per-chip [`fit_physical`]
    // exactly — the geometric sampling depends on the grid size, so a shared
    // max-grid sweep would sample small chips too coarsely.
    struct ChipPlan {
        grids: Vec<(u32, u32, u32)>,
        rects: std::collections::HashSet<(u32, u32)>,
    }
    let plans: Vec<ChipPlan> = chips
        .iter()
        .map(|phys| {
            let grids: Vec<(u32, u32, u32)> = ds
                .iter()
                .filter_map(|&d| derive_logical(phys, d).ok().map(|a| (d, a.n, a.m)))
                .collect();
            let (max_n, max_m) = grids
                .iter()
                .fold((0u32, 0u32), |(mn, mm), &(_, n, m)| (mn.max(n), mm.max(m)));
            let rects = size_samples(q, max_n.saturating_sub(1), max_m.saturating_sub(1))
                .into_iter()
                .collect();
            ChipPlan { grids, rects }
        })
        .collect();

    // The union of every chip's sampled rectangles — each compiled once.
    let all_rects: Vec<(u32, u32)> = plans
        .iter()
        .flat_map(|p| p.rects.iter().copied())
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .collect();

    all_rects
        .into_par_iter()
        .flat_map_iter(|(dn, dm)| {
            let mut out = Vec::new();
            let Some(ops) = compile_rect(circuit, dn, dm) else {
                return out;
            };
            // Per distance, evaluate this rectangle at most once (chip-independent),
            // then attribute to every chip that sampled it and whose grid admits it.
            for &d in &ds {
                let mut eval: Option<Evaluation> = None;
                for (ci, plan) in plans.iter().enumerate() {
                    if !plan.rects.contains(&(dn, dm)) {
                        continue;
                    }
                    let Some(&(_, n, m)) = plan.grids.iter().find(|g| g.0 == d) else {
                        continue;
                    };
                    // data region + its corridor (dn+1, dm+1) must fit the patch grid.
                    if dn < n && dm < m {
                        if eval.is_none() {
                            match evaluate(circuit, &ops, d, noise, Rigor::Boundary) {
                                Ok(e) => eval = Some(e),
                                Err(_) => break,
                            }
                        }
                        out.push((
                            ci,
                            Fit {
                                data_n: dn,
                                data_m: dm,
                                eval: eval.clone().expect("set above"),
                            },
                        ));
                    }
                }
            }
            out
        })
        .collect()
}

/// Score a *fixed* program (e.g. a loaded artifact from another compiler) at each
/// odd distance a physical chip admits. The ops are distance-free, so this re-scores
/// the same program per `d` — no recompilation, unlike [`fit_physical`]. The chip
/// enters only as a feasibility ceiling: `derive_logical(phys, d)` shrinks the
/// logical grid as `d` grows, and the program's footprint must still fit it.
///
/// Returns one `(d, Evaluation)` per feasible distance. Use this to score a *given*
/// artifact across distances; use [`fit_physical`] to *generate* the best layout.
pub fn score_across_d(
    circuit: &Circuit,
    ops: &[PhysicalOp],
    phys: &PhysicalArch,
    d_range: RangeInclusive<u32>,
    noise: &NoiseParams,
) -> Vec<(u32, Evaluation)> {
    // (cols, rows) the program occupies, independent of distance.
    let (cols, rows) = lattice_extent(ops);
    let mut start = *d_range.start();
    if start.is_multiple_of(2) {
        start += 1;
    }
    (start..=*d_range.end())
        .step_by(2)
        .filter_map(|d| {
            let grid = derive_logical(phys, d).ok()?;
            // n = height/pitch (rows), m = width/pitch (cols).
            if rows as u32 > grid.n || cols as u32 > grid.m {
                return None;
            }
            evaluate(circuit, ops, d, noise, Rigor::Boundary)
                .ok()
                .map(|eval| (d, eval))
        })
        .collect()
}

/// The distance minimising `t_success` for a fixed program on a chip, or `None` if
/// it fits at no feasible distance (or fails to certify).
pub fn best_distance(
    circuit: &Circuit,
    ops: &[PhysicalOp],
    phys: &PhysicalArch,
    d_range: RangeInclusive<u32>,
    noise: &NoiseParams,
) -> Option<(u32, Evaluation)> {
    score_across_d(circuit, ops, phys, d_range, noise)
        .into_iter()
        .min_by(|a, b| {
            a.1.ler
                .t_success_s()
                .partial_cmp(&b.1.ler.t_success_s())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
}

/// The sampled rectangle minimising `objective` (e.g. `|e| e.volume.bbox` or
/// `|e| e.volume.active`). `None` if `fits` is empty.
pub fn argmin(fits: &[Fit], objective: impl Fn(&Evaluation) -> f64) -> Option<&Fit> {
    fits.iter().min_by(|a, b| {
        objective(&a.eval)
            .partial_cmp(&objective(&b.eval))
            .unwrap_or(std::cmp::Ordering::Equal)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::logical::{LogicalOp, LogicalQubit};

    fn cnot_chain(nq: u32) -> Circuit {
        let mut c = Circuit::new(nq);
        for q in 0..nq.saturating_sub(1) {
            c.push(LogicalOp::cnot(LogicalQubit(q), LogicalQubit(q + 1)))
                .unwrap();
        }
        for q in 0..nq {
            c.push(LogicalOp::t(LogicalQubit(q))).unwrap();
        }
        c
    }

    #[test]
    fn every_fit_stays_within_the_grid() {
        let c = cnot_chain(9);
        let noise = NoiseParams::default();
        let fits = fit_logical(&c, 12, 12, 7, &noise);
        assert!(!fits.is_empty());
        for f in &fits {
            // The reserved region plus its corridor must fit the patch grid.
            assert!(f.data_n < 12 && f.data_m < 12);
            // Routing never spills past the chosen rectangle: the compiled bounding
            // box stays within the region plus its one corridor row/column. (`bbox_n`
            // is the x-extent = columns = `data_m`; `bbox_m` the y-extent = `data_n`.)
            assert!(f.eval.space.bbox_n <= f.data_m + 1 && f.eval.space.bbox_m <= f.data_n + 1);
        }
    }

    #[test]
    fn cost_is_log_by_log_not_area() {
        // A grid whose area hugely exceeds the qubit count must not enumerate it.
        let c = cnot_chain(4);
        let noise = NoiseParams::default();
        let fits = fit_logical(&c, 40, 40, 5, &noise);
        // ~log_1.4(39)^2 ≈ 120 — far below the 39*39 = 1521 rectangles in the grid.
        assert!(fits.len() < 300, "got {} samples", fits.len());
        // The footprint spans from near-compact up toward the full grid.
        let min_patches = fits
            .iter()
            .map(|f| f.eval.space.bbox_patches)
            .min()
            .unwrap();
        let max_patches = fits
            .iter()
            .map(|f| f.eval.space.bbox_patches)
            .max()
            .unwrap();
        assert!(max_patches > min_patches);
    }

    #[test]
    fn elongated_grid_sweeps_the_long_axis() {
        // A 4 x 80 grid: width is capped at 3, so the only real dial is the length.
        // The sweep must reach long, thin rectangles — an aspect-locked sweep never
        // would. Cost stays small: ~3 widths x log(79) lengths.
        let c = cnot_chain(9);
        let noise = NoiseParams::default();
        let fits = fit_logical(&c, 4, 80, 5, &noise);
        assert!(!fits.is_empty());
        let widest = fits.iter().map(|f| f.data_n).max().unwrap();
        let longest = fits.iter().map(|f| f.data_m).max().unwrap();
        assert!(widest <= 3, "width capped by the grid");
        assert!(
            longest >= 40,
            "the long axis is actually swept, got {longest}"
        );
        assert!(
            fits.len() < 80,
            "stays cheap on a long grid: {}",
            fits.len()
        );
    }

    #[test]
    fn fit_physical_sweeps_d_and_layout() {
        use crate::arch::PhysicalArch;
        let c = cnot_chain(9);
        let phys = PhysicalArch::new(96, 96).unwrap();
        let noise = NoiseParams::default();
        let fits = fit_physical(&c, &phys, 3..=11, &noise);
        assert!(!fits.is_empty());
        // More than one distance is represented in the operating points.
        let ds: std::collections::HashSet<u32> = fits.iter().map(|f| f.eval.d).collect();
        assert!(ds.len() >= 2, "swept multiple d: {ds:?}");
        // Every point fits the grid its distance carves from the chip.
        for f in &fits {
            let grid = crate::arch::derive_logical(&phys, f.eval.d).unwrap();
            assert!(f.data_n < grid.n && f.data_m < grid.m);
        }
        // The time-to-solution optimum is a real, finite operating point.
        let best = argmin(&fits, |e| e.ler.t_success_s()).unwrap();
        assert!(best.eval.ler.t_success_s().is_finite());
    }

    #[test]
    fn score_across_d_sweeps_a_fixed_artifact() {
        use crate::arch::PhysicalArch;
        let c = cnot_chain(9);
        // A fixed compiled program (stands in for a loaded artifact).
        let ops = compile_rect(&c, 4, 4).unwrap();
        let phys = PhysicalArch::new(96, 96).unwrap();
        let noise = NoiseParams::default();

        let curve = score_across_d(&c, &ops, &phys, 3..=15, &noise);
        assert!(!curve.is_empty());
        // The same program is scored at several distances (no recompile).
        let ds: Vec<u32> = curve.iter().map(|(d, _)| *d).collect();
        assert!(ds.len() >= 2 && ds.iter().all(|d| d % 2 == 1));
        // Feasibility ceiling: the grid shrinks with d, so distances are bounded.
        let (cols, rows) = lattice_extent(&ops);
        for (d, _) in &curve {
            let g = crate::arch::derive_logical(&phys, *d).unwrap();
            assert!(rows as u32 <= g.n && cols as u32 <= g.m);
        }
        let (_, eval) = best_distance(&c, &ops, &phys, 3..=15, &noise).unwrap();
        assert!(eval.ler.t_success_s().is_finite());
    }

    #[test]
    fn argmin_picks_a_real_sample() {
        let c = cnot_chain(12);
        let noise = NoiseParams::default();
        let fits = fit_logical(&c, 16, 16, 7, &noise);
        let best = argmin(&fits, |e| e.volume.bbox).unwrap();
        // The winner's volume is the minimum over the trace.
        let min = fits
            .iter()
            .map(|f| f.eval.volume.bbox)
            .fold(f64::INFINITY, f64::min);
        assert_eq!(best.eval.volume.bbox, min);
    }
}
