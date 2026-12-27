//! Timeslice SVG renderer for compiled physical programs.
//!
//! Renders a program as one large SVG of row-wrapped 2-D lattice panels —
//! one panel per logical timestep, drawing the grid, patches occupying it
//! (data qubits, magic/|Y> states), and the operations active during that
//! step (merge corridors, CNOT marks, slide arrows, gate badges).
//!
//! Conventions: `+x` east, `+y` north (panels draw `y` upward). A panel
//! labelled `t=k` covers `[k, k+step)` of the ASAP schedule (`step` is the
//! panel width, 1.0 by default; a finer step like 0.5 separates ops whose
//! ASAP starts are half-integers, e.g. a `PrepareY`). Data patches show their
//! orientation as boundary pairs — X dashed, Z solid; so [`Rotation::Xz`]
//! draws dashed W/E edges and an H visibly flips them.

use std::collections::HashMap;
use std::fmt::Write;

use crate::ir::dag::Operation;
use crate::ir::logical::LogicalQubit;
use crate::ir::physical::{PhysicalOp, PhysicalQubit, Rotation};
use crate::ir::state::LatticeState;

// --- layout constants (mirror Python viz.py) ---
const TILE: f64 = 36.0;
const INSET: f64 = 3.0;
const PAD: f64 = 10.0;
const TITLE_H: f64 = 18.0;
const GAP: f64 = 14.0;
const MARGIN: f64 = 12.0;

const GRID_COLOR: &str = "#d3d7dd";
const PANEL_EDGE: &str = "#c4c9d0";
const TITLE_COLOR: &str = "#5b606b";
const DATA: &str = "#4477aa";
const DATA_FILL: &str = "#dce6f2";
const MAGIC: &str = "#ee7733";
const MAGIC_FILL: &str = "#fde4d3";
const Y: &str = "#aa3377";
const Y_FILL: &str = "#f1dae8";
const CNOT_COLOR: &str = "#228833";
const MOVE_COLOR: &str = "#66677a";
const BADGE_CLIFFORD: &str = "#447";

#[derive(Debug, Clone, Copy)]
pub struct VizOptions {
    pub columns: usize,
    pub t_start: u32,
    pub t_stop: Option<u32>,
    /// Panel width in schedule time. 1.0 = one panel per integer timestep; a
    /// finer step (e.g. 0.5) splits each step into sub-panels.
    pub step: f64,
}

impl Default for VizOptions {
    fn default() -> Self {
        Self {
            columns: 8,
            t_start: 0,
            t_stop: None,
            step: 1.0,
        }
    }
}

/// Render `ops` as one SVG of per-timestep lattice panels.
pub fn render_svg(
    ops: &[PhysicalOp],
    lattice_n: usize,
    lattice_m: usize,
    opts: VizOptions,
) -> Result<String, String> {
    let (occupancies, activities, timespan) = replay(ops, lattice_n, lattice_m)?;
    let last_default = timespan.ceil().max(1.0) as u32;
    let last = opts.t_stop.unwrap_or(last_default);
    let last = last.max(opts.t_start + 1);
    let step = if opts.step > 0.0 { opts.step } else { 1.0 };
    // Panels tile [t_start, last) at `step` granularity. Step from an integer
    // start by halves/etc. stays exact in f64 for the common 0.5/0.25 steps.
    let n_panels = (((last - opts.t_start) as f64) / step).ceil() as usize;
    let ticks: Vec<f64> = (0..n_panels)
        .map(|i| opts.t_start as f64 + i as f64 * step)
        .collect();

    let cols = opts.columns.max(1).min(ticks.len().max(1));
    let panel_w = lattice_n as f64 * TILE + 2.0 * PAD;
    let panel_h = lattice_m as f64 * TILE + 2.0 * PAD + TITLE_H;
    let rows = ticks.len().div_ceil(cols);
    let width = 2.0 * MARGIN + cols as f64 * panel_w + (cols.saturating_sub(1)) as f64 * GAP;
    let height = 2.0 * MARGIN + rows as f64 * panel_h + (rows.saturating_sub(1)) as f64 * GAP;

    let mut body = String::with_capacity(8 * 1024);
    for (index, &tick) in ticks.iter().enumerate() {
        let ox = MARGIN + (index % cols) as f64 * (panel_w + GAP);
        let oy = MARGIN + (index / cols) as f64 * (panel_h + GAP);
        let mut panel = Panel::new(ox, oy, lattice_n, lattice_m, tick);
        let t_lo = tick;
        let t_hi = tick + step;
        for activity in &activities {
            let instant =
                activity.start == activity.end && t_lo <= activity.start && activity.start < t_hi;
            if instant || (activity.start < t_hi && activity.end > t_lo) {
                draw_activity(&mut panel, &activity.op);
            }
        }
        for occ in &occupancies {
            if occ.t0 <= t_lo && t_lo < occ.t1 {
                panel.occupant(occ);
            }
        }
        panel.write_fragments(&mut body);
    }

    let mut svg = String::with_capacity(body.len() + 1024);
    // Declare UTF-8 so the magic-state glyph (`✦`, U+2726) is decoded as one
    // character; without it a Latin-1 fallback renders its three UTF-8 bytes as
    // the mojibake `âœ¦`.
    svg.push_str(r#"<?xml version="1.0" encoding="UTF-8"?>"#);
    write!(
        svg,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">"##,
        w = fmt_num(width),
        h = fmt_num(height),
    )
    .unwrap();
    svg.push_str(r##"<style>text{font-family:Helvetica,Arial,sans-serif}"##);
    write!(svg, r##".title{{font-size:11px;fill:{TITLE_COLOR}}}"##).unwrap();
    svg.push_str(
        r##".lbl{font-size:12px;font-weight:600;text-anchor:middle;dominant-baseline:central}"##,
    );
    svg.push_str(
        r##".badge{font-size:8px;font-weight:700;text-anchor:middle;dominant-baseline:central}"##,
    );
    svg.push_str("</style>");
    write!(
        svg,
        r##"<defs><marker id="arrow" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L8 4L0 8z" fill="{MOVE_COLOR}"/></marker></defs>"##,
    )
    .unwrap();
    write!(
        svg,
        r##"<rect width="{w}" height="{h}" fill="#f6f7f9"/>"##,
        w = fmt_num(width),
        h = fmt_num(height),
    )
    .unwrap();
    svg.push_str(&body);
    svg.push_str("</svg>");
    Ok(svg)
}

// --------------------- replay ---------------------

#[derive(Debug, Clone)]
struct Occupancy {
    cell: PhysicalQubit,
    kind: OccKind,
    label: String,
    rotation: Option<Rotation>,
    t0: f64,
    t1: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OccKind {
    Data,
    Magic,
    YState,
}

#[derive(Debug, Clone)]
struct Activity {
    op: PhysicalOp,
    start: f64,
    end: f64,
}

#[derive(Debug, Clone)]
struct OpenState {
    kind: OccKind,
    label: String,
    rotation: Option<Rotation>,
    t0: f64,
}

fn replay(
    ops: &[PhysicalOp],
    lattice_n: usize,
    lattice_m: usize,
) -> Result<(Vec<Occupancy>, Vec<Activity>, f64), String> {
    let mut state = LatticeState::new(lattice_n, lattice_m).map_err(|e| e.to_string())?;
    let mut open: HashMap<PhysicalQubit, OpenState> = HashMap::new();
    let mut occupancies: Vec<Occupancy> = Vec::new();
    let mut activities: Vec<Activity> = Vec::new();

    fn close(
        open: &mut HashMap<PhysicalQubit, OpenState>,
        occupancies: &mut Vec<Occupancy>,
        cell: PhysicalQubit,
        at: f64,
    ) -> Option<OpenState> {
        let s = open.remove(&cell)?;
        occupancies.push(Occupancy {
            cell,
            kind: s.kind,
            label: s.label.clone(),
            rotation: s.rotation,
            t0: s.t0,
            t1: at,
        });
        Some(s)
    }

    for op in ops {
        let operands = op.operands();
        let start = operands
            .iter()
            .map(|p| state.free_time(*p))
            .fold(0.0f64, f64::max);
        let end = start + op.duration();
        state.apply(op).map_err(|e| e.to_string())?;
        match op {
            PhysicalOp::Alloc {
                qubit,
                patch,
                rotation,
            } => {
                open.insert(
                    *patch,
                    OpenState {
                        kind: OccKind::Data,
                        label: qubit_label(*qubit),
                        rotation: Some(*rotation),
                        t0: start,
                    },
                );
            }
            PhysicalOp::Free { patch } => {
                close(&mut open, &mut occupancies, *patch, start);
            }
            PhysicalOp::CultivateMagic { patch } => {
                open.insert(
                    *patch,
                    OpenState {
                        kind: OccKind::Magic,
                        label: "✦".into(),
                        rotation: None,
                        t0: start,
                    },
                );
                activities.push(Activity {
                    op: op.clone(),
                    start,
                    end,
                });
            }
            PhysicalOp::BellPrep { a, b, .. } => {
                for half in [a, b] {
                    open.insert(
                        *half,
                        OpenState {
                            kind: OccKind::YState,
                            label: "B".into(),
                            rotation: None,
                            t0: start,
                        },
                    );
                }
                activities.push(Activity {
                    op: op.clone(),
                    start,
                    end,
                });
            }
            PhysicalOp::TeleCnot {
                ctrl_half,
                tgt_half,
                ..
            } => {
                close(&mut open, &mut occupancies, *ctrl_half, end);
                close(&mut open, &mut occupancies, *tgt_half, end);
                activities.push(Activity {
                    op: op.clone(),
                    start,
                    end,
                });
            }
            PhysicalOp::PrepareY { patch } => {
                open.insert(
                    *patch,
                    OpenState {
                        kind: OccKind::YState,
                        label: "Y".into(),
                        rotation: None,
                        t0: start,
                    },
                );
                activities.push(Activity {
                    op: op.clone(),
                    start,
                    end,
                });
            }
            PhysicalOp::Move { source, dest, .. } => {
                if let Some(prev) = close(&mut open, &mut occupancies, *source, end) {
                    open.insert(*dest, OpenState { t0: end, ..prev });
                }
                activities.push(Activity {
                    op: op.clone(),
                    start,
                    end,
                });
            }
            PhysicalOp::Reconfigure { moves } => {
                // Close source first, then re-insert at dest.
                let dests: Vec<(PhysicalQubit, PhysicalQubit)> = moves
                    .iter()
                    .map(|&(src, dir)| {
                        let (dx, dy) = dir.offset();
                        (src, PhysicalQubit::new(src.x + dx, src.y + dy))
                    })
                    .collect();
                let mut relocated: Vec<(PhysicalQubit, OpenState)> = Vec::new();
                for (src, dst) in &dests {
                    if let Some(prev) = close(&mut open, &mut occupancies, *src, end) {
                        relocated.push((*dst, prev));
                    }
                }
                for (dst, prev) in relocated {
                    open.insert(dst, OpenState { t0: end, ..prev });
                }
                activities.push(Activity {
                    op: op.clone(),
                    start,
                    end,
                });
            }
            PhysicalOp::T { .. } => {
                // The magic patch stays occupied (spent) until its MeasureY
                // correction closes it.
                activities.push(Activity {
                    op: op.clone(),
                    start,
                    end,
                });
            }
            PhysicalOp::MeasureY { patch } => {
                close(&mut open, &mut occupancies, *patch, end);
                activities.push(Activity {
                    op: op.clone(),
                    start,
                    end,
                });
            }
            PhysicalOp::S { y_patch, .. } => {
                close(&mut open, &mut occupancies, *y_patch, end);
                activities.push(Activity {
                    op: op.clone(),
                    start,
                    end,
                });
            }
            PhysicalOp::H { patch } | PhysicalOp::Rotate { patch, .. } => {
                // Split occupancy so each slice shows the orientation that holds.
                if let Some(prev) = close(&mut open, &mut occupancies, *patch, start) {
                    open.insert(
                        *patch,
                        OpenState {
                            t0: start,
                            rotation: prev.rotation.map(Rotation::flip),
                            ..prev
                        },
                    );
                }
                activities.push(Activity {
                    op: op.clone(),
                    start,
                    end,
                });
            }
            PhysicalOp::Cnot { .. } | PhysicalOp::X { .. } | PhysicalOp::Z { .. } => {
                activities.push(Activity {
                    op: op.clone(),
                    start,
                    end,
                });
            }
        }
    }
    let timespan = state.timespan();
    let leftover: Vec<PhysicalQubit> = open.keys().copied().collect();
    for cell in leftover {
        close(&mut open, &mut occupancies, cell, timespan);
    }
    Ok((occupancies, activities, timespan))
}

fn qubit_label(q: LogicalQubit) -> String {
    // Synthetic ids (id > some threshold) get an empty label; real ids get printed.
    // Mirror Python: just stringify the id.
    q.0.to_string()
}

// --------------------- Panel ---------------------

struct Panel {
    ox: f64,
    oy: f64,
    lattice_m: usize,
    under: String,
    tiles: String,
    over: String,
    badges_at: HashMap<(i32, i32), usize>,
}

impl Panel {
    fn new(ox: f64, oy: f64, lattice_n: usize, lattice_m: usize, tick: f64) -> Self {
        let mut under = String::with_capacity(512);
        let w = lattice_n as f64 * TILE + 2.0 * PAD;
        let h = lattice_m as f64 * TILE + 2.0 * PAD + TITLE_H;
        write!(
            under,
            r##"<rect x="{}" y="{}" width="{}" height="{}" rx="6" fill="#ffffff" stroke="{}"/>"##,
            fmt_num(ox),
            fmt_num(oy),
            fmt_num(w),
            fmt_num(h),
            PANEL_EDGE
        )
        .unwrap();
        write!(
            under,
            r##"<text class="title" x="{}" y="{}">t={}</text>"##,
            fmt_num(ox + PAD),
            fmt_num(oy + PAD + 4.0),
            fmt_num(tick)
        )
        .unwrap();
        let x0 = ox + PAD;
        let y0 = oy + PAD + TITLE_H;
        let mut path = String::with_capacity(64);
        for i in 0..=lattice_n {
            write!(
                path,
                "M{} {}v{}",
                fmt_num(x0 + i as f64 * TILE),
                fmt_num(y0),
                fmt_num(lattice_m as f64 * TILE)
            )
            .unwrap();
        }
        for j in 0..=lattice_m {
            write!(
                path,
                "M{} {}h{}",
                fmt_num(x0),
                fmt_num(y0 + j as f64 * TILE),
                fmt_num(lattice_n as f64 * TILE)
            )
            .unwrap();
        }
        write!(
            under,
            r##"<path d="{path}" stroke="{GRID_COLOR}" fill="none"/>"##
        )
        .unwrap();
        Self {
            ox,
            oy,
            lattice_m,
            under,
            tiles: String::with_capacity(2048),
            over: String::with_capacity(1024),
            badges_at: HashMap::new(),
        }
    }

    fn origin(&self, cell: PhysicalQubit) -> (f64, f64) {
        let x = self.ox + PAD + cell.x as f64 * TILE;
        let y = self.oy + PAD + TITLE_H + (self.lattice_m as f64 - 1.0 - cell.y as f64) * TILE;
        (x, y)
    }

    fn center(&self, cell: PhysicalQubit) -> (f64, f64) {
        let (x, y) = self.origin(cell);
        (x + TILE / 2.0, y + TILE / 2.0)
    }

    fn corridor(&mut self, cells: &[PhysicalQubit], color: &str) {
        for cell in cells {
            let (x, y) = self.origin(*cell);
            write!(
                self.under,
                r##"<rect class="corridor" x="{}" y="{}" width="{}" height="{}" fill="{color}" opacity="0.22"/>"##,
                fmt_num(x + 1.0),
                fmt_num(y + 1.0),
                fmt_num(TILE - 2.0),
                fmt_num(TILE - 2.0)
            )
            .unwrap();
        }
    }

    fn occupant(&mut self, occ: &Occupancy) {
        let (fill, edge) = match occ.kind {
            OccKind::Data => (DATA_FILL, DATA),
            OccKind::Magic => (MAGIC_FILL, MAGIC),
            OccKind::YState => (Y_FILL, Y),
        };
        let (x, y) = self.origin(occ.cell);
        let side = TILE - 2.0 * INSET;
        if let Some(rotation) = occ.rotation {
            write!(
                self.tiles,
                r##"<rect x="{}" y="{}" width="{}" height="{}" rx="5" fill="{fill}"/>"##,
                fmt_num(x + INSET),
                fmt_num(y + INSET),
                fmt_num(side),
                fmt_num(side)
            )
            .unwrap();
            self.boundaries(x, y, edge, rotation);
        } else {
            write!(
                self.tiles,
                r##"<rect x="{}" y="{}" width="{}" height="{}" rx="5" fill="{fill}" stroke="{edge}"/>"##,
                fmt_num(x + INSET),
                fmt_num(y + INSET),
                fmt_num(side),
                fmt_num(side)
            )
            .unwrap();
        }
        let (cx, cy) = self.center(occ.cell);
        write!(
            self.tiles,
            r##"<text class="lbl" x="{}" y="{}" fill="{edge}">{}</text>"##,
            fmt_num(cx),
            fmt_num(cy),
            occ.label
        )
        .unwrap();
    }

    fn boundaries(&mut self, x: f64, y: f64, color: &str, rotation: Rotation) {
        let x0 = x + INSET;
        let y0 = y + INSET;
        let x1 = x + TILE - INSET;
        let y1 = y + TILE - INSET;
        let g = 4.0;
        let ns = format!(
            "M{} {}H{}M{} {}H{}",
            fmt_num(x0 + g),
            fmt_num(y0),
            fmt_num(x1 - g),
            fmt_num(x0 + g),
            fmt_num(y1),
            fmt_num(x1 - g)
        );
        let we = format!(
            "M{} {}V{}M{} {}V{}",
            fmt_num(x0),
            fmt_num(y0 + g),
            fmt_num(y1 - g),
            fmt_num(x1),
            fmt_num(y0 + g),
            fmt_num(y1 - g)
        );
        let (x_pair, z_pair) = match rotation {
            Rotation::Xz => (&we, &ns),
            Rotation::Zx => (&ns, &we),
        };
        write!(
            self.tiles,
            r##"<path d="{x_pair}" stroke="{color}" stroke-width="1.6" stroke-dasharray="3 2.6" fill="none"/>"##,
        )
        .unwrap();
        write!(
            self.tiles,
            r##"<path d="{z_pair}" stroke="{color}" stroke-width="1.6" fill="none"/>"##,
        )
        .unwrap();
    }

    fn prep_ring(&mut self, cell: PhysicalQubit, color: &str) {
        let (x, y) = self.origin(cell);
        let side = TILE - 2.0 * INSET;
        write!(
            self.over,
            r##"<rect x="{}" y="{}" width="{}" height="{}" rx="5" fill="none" stroke="{color}" stroke-width="1.6" stroke-dasharray="4 3"/>"##,
            fmt_num(x + INSET),
            fmt_num(y + INSET),
            fmt_num(side),
            fmt_num(side)
        )
        .unwrap();
    }

    fn cnot_marks(&mut self, control: PhysicalQubit, target: PhysicalQubit) {
        let (cx, cy) = self.origin(control);
        write!(
            self.over,
            r##"<circle cx="{}" cy="{}" r="3.5" fill="{CNOT_COLOR}"/>"##,
            fmt_num(cx + 8.0),
            fmt_num(cy + 8.0)
        )
        .unwrap();
        let (tx, ty) = self.origin(target);
        let (tx, ty, r) = (tx + 8.0, ty + 8.0, 5.5);
        write!(
            self.over,
            r##"<circle cx="{}" cy="{}" r="{}" fill="#ffffff" stroke="{CNOT_COLOR}" stroke-width="1.4"/><path d="M{} {}h{}M{} {}v{}" stroke="{CNOT_COLOR}" stroke-width="1.4"/>"##,
            fmt_num(tx),
            fmt_num(ty),
            fmt_num(r),
            fmt_num(tx - r),
            fmt_num(ty),
            fmt_num(2.0 * r),
            fmt_num(tx),
            fmt_num(ty - r),
            fmt_num(2.0 * r)
        )
        .unwrap();
    }

    fn arrow(&mut self, source: PhysicalQubit, dest: PhysicalQubit, color: &str, dashed: bool) {
        let (sx, sy) = self.center(source);
        let (dx, dy) = self.center(dest);
        let norm = ((dx - sx).powi(2) + (dy - sy).powi(2)).sqrt().max(1.0);
        let ux = (dx - sx) / norm;
        let uy = (dy - sy) / norm;
        let trim = TILE * 0.22;
        let dash = if dashed {
            r##" stroke-dasharray="5 4""##
        } else {
            ""
        };
        write!(
            self.over,
            r##"<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="{color}" stroke-width="2" marker-end="url(#arrow)"{dash}/>"##,
            fmt_num(sx + ux * trim),
            fmt_num(sy + uy * trim),
            fmt_num(dx - ux * trim),
            fmt_num(dy - uy * trim)
        )
        .unwrap();
    }

    fn badge(&mut self, cell: PhysicalQubit, text: &str, color: &str) {
        let (x, y) = self.origin(cell);
        let shift = self.badges_at.entry((cell.x, cell.y)).or_insert(0);
        let s = *shift;
        *shift += 1;
        let bx = x + TILE - 8.0 - s as f64 * 15.0;
        let by = y + 8.0;
        write!(
            self.over,
            r##"<circle cx="{}" cy="{}" r="7" fill="#ffffff" stroke="{color}"/><text class="badge" x="{}" y="{}" fill="{color}">{text}</text>"##,
            fmt_num(bx),
            fmt_num(by),
            fmt_num(bx),
            fmt_num(by)
        )
        .unwrap();
    }

    fn write_fragments(&self, out: &mut String) {
        out.push_str(&self.under);
        out.push_str(&self.tiles);
        out.push_str(&self.over);
    }
}

fn draw_activity(panel: &mut Panel, op: &PhysicalOp) {
    match op {
        PhysicalOp::Cnot {
            control,
            target,
            path,
            ..
        } => {
            let cells: Vec<PhysicalQubit> = path.iter().copied().collect();
            panel.corridor(&cells, CNOT_COLOR);
            panel.cnot_marks(*control, *target);
        }
        PhysicalOp::BellPrep { a, b, path, .. } => {
            let cells: Vec<PhysicalQubit> = path.iter().copied().collect();
            panel.corridor(&cells, Y);
            panel.prep_ring(*a, Y);
            panel.prep_ring(*b, Y);
        }
        PhysicalOp::TeleCnot {
            control,
            ctrl_half,
            tgt_half,
            target,
            ctrl_path,
            tgt_path,
        } => {
            let mut cells: Vec<PhysicalQubit> = ctrl_path.iter().copied().collect();
            cells.push(*ctrl_half);
            panel.corridor(&cells, CNOT_COLOR);
            let mut cells: Vec<PhysicalQubit> = tgt_path.iter().copied().collect();
            cells.push(*tgt_half);
            panel.corridor(&cells, CNOT_COLOR);
            panel.cnot_marks(*control, *target);
        }
        PhysicalOp::T {
            target,
            magic,
            path,
            adjoint,
        } => {
            let cells: Vec<PhysicalQubit> = path.iter().copied().collect();
            panel.corridor(&cells, MAGIC);
            panel.badge(*target, if *adjoint { "T†" } else { "T" }, MAGIC);
            panel.prep_ring(*magic, MAGIC);
        }
        PhysicalOp::S {
            target,
            y_patch,
            path,
            adjoint,
        } => {
            let cells: Vec<PhysicalQubit> = path.iter().copied().collect();
            panel.corridor(&cells, Y);
            panel.badge(*target, if *adjoint { "S†" } else { "S" }, Y);
            panel.prep_ring(*y_patch, Y);
        }
        PhysicalOp::Move { source, dest, path } => {
            let cells: Vec<PhysicalQubit> = path.iter().copied().collect();
            panel.corridor(&cells, MOVE_COLOR);
            panel.arrow(*source, *dest, MOVE_COLOR, true);
        }
        PhysicalOp::Reconfigure { moves } => {
            for &(src, dir) in moves {
                let (dx, dy) = dir.offset();
                let dest = PhysicalQubit::new(src.x + dx, src.y + dy);
                panel.arrow(src, dest, MOVE_COLOR, false);
            }
        }
        PhysicalOp::CultivateMagic { patch } => panel.prep_ring(*patch, MAGIC),
        PhysicalOp::PrepareY { patch } => panel.prep_ring(*patch, Y),
        PhysicalOp::MeasureY { patch } => panel.badge(*patch, "MY", Y),
        PhysicalOp::H { patch } => panel.badge(*patch, "H", BADGE_CLIFFORD),
        PhysicalOp::Rotate { patch, via } => {
            panel.corridor(&[*via], MOVE_COLOR);
            panel.badge(*patch, "R", BADGE_CLIFFORD);
        }
        PhysicalOp::X { patch } => panel.badge(*patch, "X", BADGE_CLIFFORD),
        PhysicalOp::Z { patch } => panel.badge(*patch, "Z", BADGE_CLIFFORD),
        PhysicalOp::Alloc { .. } | PhysicalOp::Free { .. } => {}
    }
}

fn fmt_num(v: f64) -> String {
    // Match Python's f"{v:g}" — strip trailing zeros, no scientific notation
    // for small/medium magnitudes.
    if v.fract() == 0.0 && v.abs() < 1e16 {
        format!("{}", v as i64)
    } else {
        let s = format!("{:.6}", v);
        let s = s.trim_end_matches('0').trim_end_matches('.').to_string();
        if s.is_empty() || s == "-" {
            "0".into()
        } else {
            s
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::compile;
    use crate::ir::circuit::Circuit;
    use crate::ir::logical::{LogicalOp, LogicalQubit};

    #[test]
    fn render_smoke() {
        let mut c = Circuit::new(4);
        c.push(LogicalOp::h(LogicalQubit(0))).unwrap();
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(1)))
            .unwrap();
        c.push(LogicalOp::t(LogicalQubit(1))).unwrap();
        let result = compile(&c, 3, 3).unwrap();
        let (lx, ly) = crate::eval::lattice_extent(&result);
        let svg = render_svg(&result, lx, ly, VizOptions::default()).unwrap();
        assert!(svg.starts_with(r#"<?xml version="1.0" encoding="UTF-8"?>"#));
        assert!(svg.contains("<svg"));
        assert!(svg.ends_with("</svg>"));
        assert!(svg.contains("t=0"));
    }

    #[test]
    fn render_includes_cnot_marks() {
        let mut c = Circuit::new(4);
        c.push(LogicalOp::cnot(LogicalQubit(0), LogicalQubit(3)))
            .unwrap();
        let result = compile(&c, 3, 3).unwrap();
        let (lx, ly) = crate::eval::lattice_extent(&result);
        let svg = render_svg(&result, lx, ly, VizOptions::default()).unwrap();
        // CNOT target circle stroke color appears.
        assert!(svg.contains(CNOT_COLOR));
    }

    #[test]
    fn columns_clip_window() {
        let mut c = Circuit::new(4);
        c.push(LogicalOp::h(LogicalQubit(0))).unwrap();
        let result = compile(&c, 3, 3).unwrap();
        let (lx, ly) = crate::eval::lattice_extent(&result);
        let opts = VizOptions {
            columns: 1,
            t_start: 0,
            t_stop: Some(1),
            step: 1.0,
        };
        let svg = render_svg(&result, lx, ly, opts).unwrap();
        assert!(svg.contains("t=0"));
        assert!(!svg.contains("t=1"));
    }

    #[test]
    fn half_step_splits_a_unit_into_two_panels() {
        let mut c = Circuit::new(4);
        c.push(LogicalOp::t(LogicalQubit(0))).unwrap();
        let result = compile(&c, 3, 3).unwrap();
        let (lx, ly) = crate::eval::lattice_extent(&result);
        let opts = VizOptions {
            columns: 16,
            t_start: 0,
            t_stop: Some(2),
            step: 0.5,
        };
        let svg = render_svg(&result, lx, ly, opts).unwrap();
        // [0, 2) at step 0.5 yields panels t=0, 0.5, 1, 1.5.
        for t in ["t=0", "t=0.5", "t=1", "t=1.5"] {
            assert!(svg.contains(t), "missing panel {t}");
        }
    }
}
