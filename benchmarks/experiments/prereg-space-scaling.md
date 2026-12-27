# TACO and Litinski space scaling

## Hypothesis

Litinski has lower asymptotic logical-space overhead than matched TACO, and
the teaser's ordering reversal is caused by feasibility and code-distance
effects.

## Expected figure

Circuit qubits appear on the x-axis. The first panel shows logical tiles per
circuit qubit; the second shows each system's minimum feasible physical qubits
divided by the FLASQ physical minimum. TACO and Litinski are separate series,
with trajectories connecting sizes from the same circuit family.

## Kill criteria

Reject the explanation if TACO remains smaller in both metrics for most large
circuits and circuit families.

## Baselines

Compare matched TACO against Litinski's minimum-space compact block. Normalize
logical layout by circuit qubits and feasible physical layout by the same
per-circuit FLASQ minimum. Use the existing 35-circuit dataset without reruns.

## Budget

Five minutes on the current machine using existing data only.
