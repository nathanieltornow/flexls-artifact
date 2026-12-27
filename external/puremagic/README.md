# PureMagic: a dynamic scheduler for lattice surgery

A from-scratch reimplementation of the system described in

> S. Hofmeyr, M. Weiden, J. Kalloor, J. D. Kubiatowicz, C. Iancu.
> *PureMagic: A Dynamic Scheduler for Lattice Surgery.* arXiv:2512.06484.

PureMagic schedules fault-tolerant quantum computation on surface codes. It
replaces dedicated magic-state distillation factories with **magic-state
cultivation on dual-purpose ancilla patches**: every non-data patch both routes
lattice-surgery operations and cultivates magic states, dropping and restarting
cultivation on demand when a patch is needed for routing. This interruption
naturally truncates the long tail of cultivation times and eliminates the large,
static footprint of distillation.

This repository reproduces the paper's pipeline end to end:

1. **Transpilation** of Clifford+T circuits to Pauli products with a weight limit
   `omega` (`src/puremagic/transpile.py`).
2. **Surface-code layouts** — bus routing and PureMagic
   (`src/puremagic/layout.py`).
3. A **magic-state cultivation model** fit to an exponential
   (`src/puremagic/cultivation.py`).
4. A real-time **scheduler** — greedy Steiner-forest packing and A* routing
   (`src/puremagic/scheduler.py`).
5. A **logical-cycle simulator** with stochastic cultivation and T-injection
   failures (`src/puremagic/simulator.py`).
6. **FLASQ** spacetime-volume lower bounds (`src/puremagic/flasq.py`).

## Layout

```
src/puremagic/
  pauli.py        signed Pauli operators in the symplectic representation
  transpile.py    Clifford+T -> Pauli products, tableau frame, weight limit omega
  circuits.py     Benchpress circuit loading + Solovay-Kitaev Clifford+T lowering
  layout.py       bus-routing and PureMagic patch layouts on a 2D grid
  cultivation.py  cultivation timing model (exponential fit, lambda = 0.00227)
  scheduler.py    A*, shortest-path-heuristic Steiner trees, greedy packing, deps
  simulator.py    cycle-by-cycle PBC execution with interruption + T-failures
  flasq.py        FLASQ Algorithm 1 (conservative and optimistic bounds)
  metrics.py      spacetime volume V = N*L and efficiency E = 1/V
  dascot.py       integration hook for the wisq (DASCOT) comparison
data/circuits/    the 28 Benchpress benchmark circuits (OpenQASM 2.0)
experiments/      Table I and figure scripts
figures/          rendered reproduction figures (regenerate with run_all.py)
tests/            unit and integration tests
```

## Setup

The project uses [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned for
qiskit/bqskit compatibility.

```sh
uv sync          # create the environment and install dependencies
uv run pytest    # run the test suite
```

## Reporting depth, timesteps, and footprint

```sh
# PPM depth, space footprint N, scheduled timesteps L, and volume V = N*L
uv run puremagic-report QV_8 Heisenberg_64 --omega 1

# Fast: depth and footprint only, no simulation
uv run puremagic-report --no-sim --omega 1        # all 29 circuits

# Deterministic cultivation time (e.g. exactly 2 cycles, no exponential variance)
uv run puremagic-report QV_8 --omega 1 --cultivation 2.0
```

The PPM depth is the qubit-level critical path of the Pauli-product circuit (the
reaction-limited lower bound on timesteps); the footprint is the layout patch
count N; the timesteps L come from simulation and satisfy `L >= depth`, the gap
being routing contention and magic-supply stalls.

## Reproducing the results

```sh
cd experiments
# Table I: gate counts, T-gate (Pauli product) counts, Cliffords, depth
uv run python table1.py --circuits DNN_8 QV_8 QFT_16 Heisenberg_9

# All figures on a fast representative subset (results cached under ../results/)
uv run python run_all.py

# All 29 benchmarks across cores (intended for a many-core machine).  Lower the
# Solovay-Kitaev degree for tractability; PUREMAGIC_RECURSION must match when the
# figures are generated so they read the right cache.
PUREMAGIC_RECURSION=1 uv run python sweep_parallel.py --full --workers 64
PUREMAGIC_RECURSION=1 uv run python fig_efficiency.py --full --no-latex
```

### DASCOT (wisq) comparison

`wisq` has heavy, conflicting dependencies, so run it in its own environment
(needs Java 21):

```sh
uv run python export_qasm.py --circuits Heisenberg_9 QFT_16 QV_8   # write QASM
# in a separate wisq venv with Java on PATH:
python run_wisq.py --circuits Heisenberg_9 QFT_16 QV_8 --timeout 2000
uv run python fig_dascot.py --no-latex                              # Figure 10
```

Individual figures:

| Script                 | Paper figure | What it shows                                              |
|------------------------|--------------|-----------------------------------------------------------|
| `fig_cultivation.py`   | 7, 13        | cultivation CDF; bus-vs-PureMagic cultivation truncation  |
| `fig_efficiency.py`    | 8            | PureMagic efficiency improvement over bus routing         |
| `fig_weight_limit.py`  | 12           | cycles and Clifford count versus `omega`                  |
| `fig_flasq.py`         | 11           | scheduled volume versus FLASQ bounds                      |
| `fig_tfailures.py`     | 15           | efficiency loss from T-state injection failures           |

Pass `--no-latex` if you do not have a TeX installation.

## What is reproduced, and how faithfully

**Reproduced quantitatively:**

- The cultivation model recovers the paper's fitted rate `lambda = 0.00227`, a
  mean of 26 logical cycles at code distance `d = 17`, and a raw distribution
  whose median (18) and 90th percentile (60) match the bus-routing distribution
  of Figure 13.
- PureMagic uses fewer total patches than bus routing across all sizes, with the
  cultivator count scaling as the perimeter for bus routing and as the area for
  PureMagic (Figure 9 mechanism, Figure 5 layouts).
- Across all 29 benchmarks, PureMagic improves efficiency over bus routing by 18%
  to 134% (most circuits 40%-100%), comparable to the paper's 40%-150% (Figure 8).
- Interruption truncates the cultivation-time distribution seen by PureMagic
  (median ~6 cycles) far below bus routing, which sees the raw distribution
  (median ~19, mean ~26), matching Figure 13.
- T-state injection failures cost ~33% efficiency at omega=infinity (the ceiling
  for 50% serial correction overhead) and less at omega=1 (Figure 15).
- Transpilation is unitarily equivalent to the input Clifford+T circuit at every
  weight limit, verified by statevector comparison on random circuits
  (`tests/test_equivalence.py`).
- The transpiler reproduces the depth reduction at `omega = 1` for dense circuits
  (2.8x-4.9x for DNN/QV/QAOA/QFT, within the paper's 1.4x-25.7x range) and keeps
  the flushed Clifford count near 1% of the T count.
- FLASQ Algorithm 1 is implemented directly; PureMagic scheduled volumes fall
  between the conservative and optimistic bounds while bus routing lies above the
  conservative bound (Figure 11).
- T-state injection failures reduce efficiency more at `omega = infinity`
  (multi-operator corrections) than at `omega = 1` (Figure 15).

**Approximated or deviating (documented):**

- **Absolute T-gate counts.** The paper lowers circuits to Clifford+T with
  BQSKit at an unspecified tolerance. We use qiskit's Solovay-Kitaev at recursion
  degree 2, which gives T-counts of the right order but not identical to Table I.
  Every reported metric is a ratio at a fixed circuit, so the overall T-scale
  cancels. The *input* gate counts (Table I "Standard Gates") match exactly,
  since the circuits are the unmodified Benchpress instances.
- **Heisenberg depth reduction.** The square-Heisenberg circuits are dominated by
  `CX-Rz-CX` blocks that locally cancel in the Clifford frame under our lowering,
  so their `omega = infinity` Pauli products stay light (weight ~2) and the
  `omega = 1` depth reduction is muted (~1x) rather than the paper's ~2.4x. Dense
  circuits, where the frame accumulates heavy products, show the expected
  reduction. The weight-limit figure therefore defaults to a dense circuit.
- **Layout is tile-accurate, routing is patch-level.** Double-qubit data patches
  span 2x1 tile rectangles (matching the paper's Figure 4 patch counts: the
  eight-qubit bus layout is 8 data + 27 bus + 24 magic tiles); routing is modeled
  at the patch (not physical-qubit edge) level. Data patches are held exclusively
  per cycle, which captures inter-product contention but not which operator
  boundary a bus attaches to.
- **DASCOT comparison (Figure 10).** Wired to the external `wisq` tool (run via
  `run_wisq.py --mode scmr`, volume = time steps x device area, augmented by 121
  distillation patches per magic port for the with-preparation panel). `wisq` is
  not vendored (it needs Java 21 and has heavy, conflicting dependencies); install
  it separately. With preparation costs included, PureMagic is an order of
  magnitude more efficient, matching the paper's "up to 15x" claim.
- **FLASQ optimistic costs.** Algorithm 1 and the conservative Table-I gate costs
  are implemented exactly; the optimistic gate costs (FLASQ Appendix A) are
  reconstructed as reduced routing and cultivation-packing overheads.

## Benchmark circuits

The 28 OpenQASM circuits under `data/circuits/` are taken unmodified from
[Benchpress](https://github.com/Qiskit/benchpress) (Apache-2.0); see
`data/circuits/SOURCE.md` for the file mapping. Hubbard(18) is generated
(Fermi-Hubbard, Jordan-Wigner, Trotterized) by `puremagic.circuits`.

## License

MIT (see `LICENSE`). The redistributed Benchpress circuits under `data/circuits/`
remain under the Apache License 2.0.
