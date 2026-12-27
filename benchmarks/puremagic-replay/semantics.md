# RushHour reaction/idle semantics (extracted, normative)

Source: src (read 2026-08-15). All rules below are
what RushHour charges its *own* compiled schedules; the replay applies them
unchanged to PureMagic's schedules.

## (a) Which dependency edges incur reaction latency

The reaction-exact critical path is computed in `collect_exposure`
(src/ler.rs:424-627) by a parallel per-patch clock replay:

- Only `PhysicalOp::T` operations are "reacting" (src/ler.rs:470-473:
  `let reacting = match op { PhysicalOp::T { target, magic, .. } => Some((*target, *magic)), _ => None };`).
- After a T merge completes, the extra reaction lag is added to the
  react-free time of **exactly the T's target patch and its magic patch**
  (src/ler.rs:474-480: `let lag = matches!(reacting, Some((t, m)) if *p == t || *p == m);`).
  Corridor path tiles of the T merge do NOT get the lag.
- Consequently: every later operation that touches the T's target patch (the
  data qubit) or reuses the magic patch waits the lag. This covers both the
  conditional S/MeasureY correction and any subsequent gate on the target.
- No other op class adds reaction latency: `Cnot`, `TeleCnot`, `S` (|Y>
  merge), `MeasureY`, `Move`, `Reconfigure`, `Rotate` are all non-reacting.
  S gates realized via pre-prepared |Y> states carry no decode wait; magic
  merges are the only reaction sources.
- The makespan includes the trailing decode of the final T
  (src/ler.rs:481-484: `let tail = end_r[j] + if reacting.is_some() { tr[j] } else { 0.0 }; react_makespan[j] = ...max(tail)`),
  documented at src/ler.rs:284-289 ("plus the trailing decode of the final T").
- The reaction schedule preserves the ASAP schedule as a floor: each op's
  reaction start is `max(react_free over operands, plain ASAP start)`
  (src/ler.rs:463-467, the `.max(start)`), so unblocked ops keep their
  relative timing and resource assignments.

## (b) Latency magnitude

- `t_react_steps(d) = t_react_s / (d * t_cyc_s)` (src/ler.rs:160-163), with
  defaults `t_react_s = 10e-6`, `t_cyc_s = 1e-6` (src/ler.rs:122-136), i.e.
  **t_r(d) = 10/d logical timesteps**.
- In the replay the per-distance lag array is `tr[j] = react_unit / d` with
  `react_unit = t_react_s / t_cyc_s = 10` (src/ler.rs:436-438; passed from
  src/eval.rs:397).
- The final makespan is
  `timesteps = max(timespan, t_react_steps(d) * meas_depth, react_makespan[d])`
  (src/ler.rs:674-686). `meas_depth` is the T-weighted longest path of the
  logical DAG (T weighs 1, all else 0; src/ler.rs:344-362) — the FLASQ
  measurement-depth rule. The depth-bound floor is documented as a lower
  bound of the reaction-exact makespan (src/ler.rs:287-289).

## (c) What is charged idle during a stall

RushHour does not re-attribute idle per stall event; it scales globally:

- `stretch = timesteps / timespan` (src/ler.rs:687-691).
- Idle exposure: `eps_idle = p_block * idle_blocks * stretch`
  (src/ler.rs:698). Equivalently, the schedule's time-average idle-occupied
  footprint (`idle_blocks / timespan` tiles) stays alive for the whole
  stretched makespan. `idle_blocks` are the occupied tile-timesteps of
  patches holding logical state, excluding merge activity, motion ticks and
  cultivation (src/ler.rs:11-15, 270-279).
- Merge, motion, and cultivation blocks are fixed-duration and are NOT
  stretched (src/ler.rs:699-700; src/eval.rs:348-351 "Reaction stalls hold
  the footprint for `ler.timesteps` and stretch idle by `ler.stretch`;
  merge/motion/cultivation are fixed-duration and do not stretch").
- Freed tiles are never idle-charged (a tile is charged only while it holds
  state between alloc/materialize and free/vacate; src/ler.rs:488-494,
  629-665). Corridor tiles are empty between merges (src/ler.rs:12-13).
- Additionally, each T charges one patch-worth of reaction-wait exposure:
  `eps_react = p_block * n_t * t_react_steps(d)` (src/ler.rs:701) — the
  consumed magic/target patch sitting through its own decode. RushHour
  charges this on top of the stretched idle.
- Occupied volume is reaction-aware: `active = idle_blocks * stretch +
  merge + motion + cult` and `bbox_volume = bbox_patches * timesteps`
  (src/eval.rs:352-354, 113-130). The un-stretched `volume.logical` is kept
  for diagnostics only (src/eval.rs:127-129); the summary logical-volume
  table however uses `bbox_patches * timespan` (raw) for RushHour.

## (d) How stalls enter paper_rushhour.csv

- `timesteps` column = the reaction-aware makespan `max(timespan,
  t_react*meas_depth, react_makespan[d])` (src/eval.rs:199-200 writes
  `ler.timesteps`; src/ler.rs:683-686).
- `timespan` column stays the raw ASAP makespan; `stretch` =
  timesteps/timespan (src/eval.rs:199-202).
- `idle_blocks` column stays UN-stretched (src/eval.rs:195 writes
  `space.idle_blocks`); the stall enters through `eps_idle` (stretched,
  src/ler.rs:698), `vol_active`/`vol_bbox` (src/eval.rs:352-354), and
  `wall_clock_s = t_cyc * d * timesteps` (src/ler.rs:165-169, 708).
- `t_success_s = wall_clock_s / exp(-eps_total)` (src/ler.rs:248-263).

## Mapping applied to PureMagic's schedules

- Reaction edges: per-qubit clocks; every product that touches a qubit
  written by a T product waits `t_r(d) = 10/d` lcycles after that T's end
  (target-patch rule; PM magic nodes are consumed and recultivated, and
  cultivation only gains slack during stalls, so the magic-patch half of the
  rule cannot bind at qubit granularity). Trailing decode of the last T is
  included in L'(d). Raw scheduled lcycle is a floor on every product's
  start (the `.max(start)` rule), preserving PM's order and resource
  assignments.
- Overlap allowance: the artifact legally overlaps same-qubit products on
  disjoint patches (a dynamically emitted correction S on the X data node
  runs concurrently with the next S Clifford on the Z data node of the same
  logical qubit; verified node-disjoint in the schedules). RushHour's clocks
  serialize per patch, not per logical qubit (src/ler.rs:439, keyed by
  `PhysicalQubit`), so the replay preserves each raw overlap as an
  allowance on the clock edge while still charging the full reaction lag:
  on an edge with raw overlap o, the child's constraint is
  `start'_parent + dur + lag + delay_parent - o` clamped to its raw start.
  Without this, a per-qubit clock would add serialization RushHour never
  charges itself (and the replay would exceed the
  `raw + t_r(d)*meas_depth` bound; with it, all 1890 runs satisfy the
  bound).
- Stall idle: PM's shipped exposure decomposition charges data patches for
  the full makespan (`occupied_blocks = n_data*L + occ_bus + occ_magic`) and
  bus/magic only when in use. Its idle component is exactly `n_data * L`, so
  RushHour's stretch rule `idle * (L'/L)` equals
  `occ + n_data * (L'(d) - L)`: data patches stay alive through stalls,
  routing/merge activity is not stretched — the same shape as the shipped
  `puremagic_front` stall term (plot_paper_pareto.py:504-506), now with the
  reaction-exact L'(d) instead of the depth-bound floor.
- Reaction exposure: `+ m * t_r(d)` blocks folded into the Clifford
  exposure, mirroring eps_react (same `p_block` coefficient); reported both
  with and without this term.
