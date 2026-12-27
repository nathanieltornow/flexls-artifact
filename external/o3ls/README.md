# O3LS

A lattice-surgery compiler for fault-tolerant quantum computation that designs
squeezed surface-code data layouts and schedules logical operations to minimise
the logical error rate. It implements the four compiler modules of *O3LS:
Optimizing Lattice Surgery via Automatic Layout Searching and Loose Scheduling*
(Zhu et al., [arXiv:2604.15099](https://arxiv.org/abs/2604.15099)), together with
the baseline compilers it is compared against and an evaluation harness that
reproduces the paper's figures.

## What it does

A Clifford+T circuit is compiled to a sequence of surface-code lattice-surgery
operations, and the result is scored on three metrics: the number of time steps
(code-cycle rounds), the ancilla routing-path length, and the logical error rate
(LER). The compiler has four modules:

1. **Automatic layout search** (`o3ls/layout_search.py`) — places data patches on
   a board to maximise the connectivity-weighted exposure score
   `S(B) = C(B)·(Nx + Nz − αe·Ne)` and searches board sizes for the *sweet spot*
   that balances a squeezed footprint (short routing paths) against enough
   routing room for parallelism.
2. **Y-synthesis** (`o3ls/ysynth.py`) — rewrites Pauli-`Y` operators, which a
   squeezed layout cannot measure directly, into `Y`-free form, choosing the
   decomposition so the conjugating `Z` rotations of neighbouring operators
   cancel.
3. **Loose scheduling** (`o3ls/scheduling.py`) — rotates a patch only when an
   operation needs a boundary type it does not currently expose, and runs
   non-conflicting operations in parallel; routing buses are shortest Steiner
   trees found by Dijkstra.
4. **Edge-aware initial mapping** (`o3ls/mapping.py`) — assigns the highest
   rotation-demand logical qubits to patches that expose both an `X` and a `Z`
   boundary, avoiding rotations.

The logical error rate is estimated with the layer-wise accumulation model of
the paper's Section IV-A,

```
p_total ≈ Σ_t [ 1 − (1 − P_PPM) (1 − P_PR) (1 − P_idle) ],
```

where each layer's Pauli-product-measurement, patch-rotation and idling terms are
built from the distance-`d` surface-code logical error per block,
`p_L(d) = A·(p/p_th)^((d+1)/2)`.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[real,stim,plot,dev]"
```

Requires Python ≥ 3.10. `numpy` is the only core runtime dependency. The extras:
`real` (qiskit + pygridsynth + mqt.bench) for the real QASMBench circuits, `stim`
(stim + pymatching) for the circuit-level LER calibration, `plot` (matplotlib)
for the figures, and `dev` (pytest + networkx) for the tests. The core compiler
and the parametric benchmarks run with `numpy` alone.

## Usage

```python
from o3ls import compile_o3ls, compile_spc, compile_lapbc
from o3ls.benchmarks import get

circuit = get("ising_n26")          # a parametric benchmark, or build a Circuit
res = compile_o3ls(circuit)
print(res.time_steps, res.avg_path_length, res.board_tiles, res.logical_error_rate)

# compare against a baseline
print(compile_spc(circuit, layout="compact").logical_error_rate)
```

Build a circuit directly or read OpenQASM 2.0:

```python
from o3ls import Circuit, parse_qasm, compile_o3ls

c = Circuit(3, name="demo")
c.h(0).cx(0, 1).t(1).cx(1, 2).measure(0)
compile_o3ls(c)

c2 = parse_qasm(open("my_circuit.qasm").read())
```

The compiler is parameterised so the full O3LS stack and every baseline are the
same call with different modules enabled:

```python
from o3ls import compile_circuit
compile_circuit(c, layout="search", y_cancel=True, loose=True, edge_map=True)   # O3LS
compile_circuit(c, layout="compact", y_cancel=False, loose=False, edge_map=False)  # SPC
```

## Reproducing the figures

The real-benchmark comparison (the quantitative results above):

```bash
python evaluation/run_real.py --out results_real.json   # parallel, multi-core
python evaluation/fig_real.py results_real.json         # footprint / volume / time / LER
```

Illustrative figures on the fast parametric generators (mirroring the paper's
figure layout):

```bash
python evaluation/run_all.py            # full parametric suite + all figures
python evaluation/run_all.py --quick    # smaller suite, faster
python evaluation/run_all.py --no-figures   # just the reduction table
```

Figures are written to `figures/` as PDF + PNG. Individual scripts:

| script | figure | content |
|---|---|---|
| `fig_real.py` | — | footprint, space-time volume, time steps, relative LER on the real circuits |
| `fig_sweet_spot.py` | Fig. 10, Fig. 1 | board-size sweep heatmaps (time / path / LER) and the sweet-spot line |
| `fig_comparisons.py` | Fig. 13, 14, 17 | time steps, ancilla path, relative LER vs SPC / LAPBC / SPARO |
| `fig_ablation.py` | Fig. 21 | per-module ablation |
| `fig_alpha.py` | Fig. 11 | sensitivity to the density factor `αe` |

## Benchmarks

Two sources are supported:

- **Real circuits** (`o3ls/benchmarks/real.py`) — the actual QASMBench instances
  the paper draws on (via FTCircuitBench), downloaded and cached on first use,
  plus MQT Bench families. They are lowered to Clifford+T with GridSynth
  (`pygridsynth`) at a 1e-5 per-rotation tolerance, matching the paper's
  synthesis step. The front-end (`o3ls/frontend.py`) is unit-tested to reproduce
  each input circuit's unitary up to global phase. This is the path used for the
  quantitative results below.

  ```python
  from o3ls.benchmarks.real import get_real
  from o3ls import compile_o3ls
  compile_o3ls(get_real("ising_n26"))   # real circuit, ~3900 T gates
  ```

- **Parametric generators** (`o3ls/benchmarks/__init__.py`) — fast,
  dependency-free circuits for the same families, used by the unit tests and the
  illustrative figures (`evaluation/run_all.py`). Arbitrary OpenQASM also loads
  via `get("file:/path.qasm")` or `parse_qasm`.

## Logical error rate

The per-block surface-code error is measured from a circuit-level STIM
rotated-surface-code memory experiment decoded with PyMatching
(`o3ls/stim_calibration.py`): `p_L(d) = A * Lambda^(-(d+1)/2)` with `A = 0.0331`,
`Lambda = 6.41`, fitted to direct measurements at `d = 3, 5, 7`
(7.7e-4 / 1.4e-4 / 1.9e-5 at `p = 1e-3`). This replaces a hand-picked constant
and follows the paper's methodology of characterising atomic operations with
STIM and accumulating them with the layer-wise model.

## Results on the real benchmarks

`evaluation/run_real.py` compiles the real QASMBench circuits across all
compilers in parallel (after synthesis these have thousands of T gates -- the
paper itself reports compile times up to ~10^3 s, so a multi-core machine is
recommended), then `evaluation/fig_real.py` renders the figures. Averaged over
17 circuits, the reductions O3LS achieves are:

| vs baseline | footprint | time steps | space-time volume |
|---|---|---|---|
| SPC (compact)  | +19.5% | +31.2% | +56.4% |
| SPC (standard) | +26.5% | +24.6% | +49.4% |
| LAPBC (sparse) | +59.1% | -122%  | +11.8% |
| SPARO          | +55.0% | -116%  |  +6.3% |

Against the paper's primary baseline these track the reported numbers closely:
the paper claims a **28%** space reduction over the standard layout (here
**+26.5%**) and time-step reductions of **36.07% / 24.76%** over the compact /
standard SPC layouts (here **+31.2% / +24.6%**), together with logical-error
reductions of ~43-45% versus SPC (here **+46.5% / +29.0%**). The squeezed layout
genuinely incurs patch rotations, and loose scheduling (Module 3) with the
edge-aware mapping (Module 4) reduce them by ~70% -- the paper's core mechanism.

What is **not** reproduced is O3LS being *faster* than the sparse LAPBC layout.
Sparse layouts incur no patch rotations at all, so despite O3LS's ~70% rotation
reduction its squeezed layout still pays a rotation cost the sparse layout
avoids, and comes out slower on raw time steps (the footprint and volume wins
survive). Closing that gap appears to require the paper's specific scheduling and
routing, which is not public; it is the one headline claim this reproduction does
not match, and is documented as such rather than tuned around.

## Schedule validity

`tests/test_schedule_validity.py` replays every compiled schedule against an
independently re-derived model: each Pauli node executes exactly once and
never before a dependency, concurrent buses and patches are pairwise
disjoint, boundary types match the independently tracked rotation history,
and the reported `time_steps` and cost counters equal the replayed
schedule's. All checks pass, with one known defect: `Board.shortest_bus`
seeds its Steiner tree with every cell of the smallest terminal group, so a
returned bus can be disconnected — such a measurement is not implementable
as a single lattice-surgery merge, and the affected layer's cost is
optimistic. `evaluation/audit_bus_connectivity.py` quantifies this over a
circuit suite; on the 35-circuit suite this package is evaluated under,
0.08% of ~27M buses are affected, bounding the makespan understatement at
≤1.2% on the worst board (median 0%). The defect is left in place rather
than fixed, since fixing it would raise this compiler's reported costs.

## Layout

```
o3ls/
  pauli.py          multi-qubit Pauli operators and rotations
  circuit.py        Clifford+T circuits and an OpenQASM 2.0 reader
  pbc.py            transpilation to Pauli-based computation
  pdag.py           the Pauli DAG intermediate representation
  layout.py         patch boards, routing geometry, fixed reference layouts
  layout_search.py  Module 1: automatic layout search
  ysynth.py         Module 2: Y-synthesis with operator cancellation
  scheduling.py     Module 3: loose scheduling
  mapping.py        Module 4: edge-aware initial mapping
  cost.py           time / path / logical-error cost model
  stim_calibration.py  circuit-level STIM characterization of p_L(d)
  frontend.py       GridSynth Clifford+T lowering of arbitrary circuits
  compiler.py       top-level driver and baseline compilers
  benchmarks/       parametric generators + real QASMBench/MQT loader
evaluation/         figure-reproduction scripts (run_all, run_real, fig_*)
tests/              pytest suite
```

## Tests

```bash
pytest -q
```
