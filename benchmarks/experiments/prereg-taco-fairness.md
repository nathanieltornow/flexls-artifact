# TACO matched-pricing sensitivity

## Hypothesis

RushHour remains at least 1.5x faster at matched physical qubits and leads at
least 30 of 35 circuits under every evaluated favorable TACO assumption.

## Expected figure

The x-axis lists legacy TACO, matched TACO, four one-factor sensitivity arms,
and a combined optimistic arm. The y-axis is each circuit's TACO/RushHour
time-to-success ratio at matched physical qubits. Per-circuit points appear
behind the median and interquartile range. If the hypothesis holds, every
arm's median remains at or above 1.5 and at least 30 points remain above one.

## Kill criteria

The comparative claim is not robust if any arm has a median ratio below 1.25
or RushHour leads fewer than 28 of 35 circuits.

## Baselines and arms

- `legacy`: the calibrated architecture reconstruction with amortized
  cultivation supply.
- `matched`: initially-empty, one-state producers tied to each of up to four
  compute blocks; compute blocks remain occupied through reaction latency.
- `preloaded`: matched, but every producer starts with one state ready.
- `pooled`: matched, but all producers supply every compute block globally.
- `reaction-released`: matched supply, but decoder latency does not reserve
  architecture resources; makespan still obeys the reaction-aware circuit
  critical path.
- `k<=16`: matched semantics with compute-block counts 1, 2, 4, 8, 12, and 16.
- `combined`: preloaded globally pooled producers, reaction-released resource
  scheduling, and compute-block counts through 16.

All arms use NWQEC-reduced circuits, the same cultivation table, physical
error model, feasibility threshold, and RushHour frontier. The primary metric
compares every TACO frontier point to the fastest feasible RushHour point at
no greater physical-qubit count, then takes the per-circuit median ratio.

## Budget

Thirty minutes on the current machine, using at most 32 worker processes.
