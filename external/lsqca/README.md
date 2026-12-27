# LSQCA

A code-beat-accurate floorplan simulator for surface-code fault-tolerant
quantum computing (FTQC), implementing the **Load/Store Quantum Computer
Architecture**.

> T. Kobori, Y. Suzuki, Y. Ueno, T. Tanimoto, S. Todo, Y. Tokunaga,
> *"LSQCA: Resource-Efficient Load/Store Architecture for Limited-Scale
> Fault-Tolerant Quantum Computing,"* 2025 IEEE International Symposium on
> High-Performance Computer Architecture (HPCA). [arXiv:2412.20486](https://arxiv.org/abs/2412.20486)

## The idea

A standard surface-code floorplan spends at least half its logical-qubit cells
on *auxiliary* routing space so that any qubit is immediately operable
(unit-time random access). LSQCA instead splits the plane into:

- a small **Computational Register (CR)** where logical operations run
  immediately, and
- a near-100%-density **Scan-Access Memory (SAM)** that stores idle qubits and
  serves them with *variable* latency, plus
- **Magic State Factories (MSF)** that distill the magic states consumed by
  non-Clifford (`T`) gates.

In workloads limited by magic-state generation, memory movement can overlap
with factory stalls. LSQCA exchanges random-access latency for memory density.

## What's here

| Module | Role |
| --- | --- |
| `lsqca.isa` | The instruction set (Table I): `LD`/`ST`, prep/unitary/measure, in-memory variants, `CX`, `SK` |
| `lsqca.floorplan` | `PointSAM`, `LineSAM`, `Conventional`, `HybridFloorplan` — density + seek/port-move latency models |
| `lsqca.msf` | Magic-state supply: 1 state / 15 beats / factory, `2n` buffer |
| `lsqca.simulator` | Code-beat timing with operand dependencies, concurrent SAM banks, and background magic generation |
| `lsqca.compiler` | OpenQASM 2.0 parser, Clifford+T lowering (Toffoli → 7 `T`-gadgets), SELECT-circuit generator |
| `lsqca.evaluate` | High-level density / CPI / overhead measurement |
| `experiments/` | Reproductions of Figures 13, 14, 15 |

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[plot,dev]"
```

## Quick start

```bash
# Density / CPI / execution-time overhead for a QASMBench circuit
lsqca eval multiplier_n400 --factories 1
#       design   density       CPI   overhead     #instr
#        point     0.983     ...        21.2%    1391200
#         line     0.870     ...         8.3%    1391200
# conventional     0.500     ...         0.0%    1391200

# Compile a circuit to LSQCA assembly
lsqca compile adder_n433 -o adder.lsqca

# The SELECT circuit for the w×w Heisenberg model
lsqca eval select_w11
```

From Python:

```python
from lsqca.evaluate import evaluate_benchmark
ev = evaluate_benchmark("multiplier_n400", design="line", n_factories=1)
print(ev.memory_density, ev.makespan)   # density ~0.87, makespan in code beats
```

## Space / time / volume sweep

`experiments/sweep.py` reports, per circuit, the LSQCA **space** (cells,
excluding MSF), **timesteps** (code beats), **spacetime volume**
(cells × timesteps), and memory density. It size-stratifies the selection so a
fixed count spans the size range; point it at any directory of Clifford+T QASM:

```bash
python experiments/sweep.py --count 25 --dir ~/circuits --design line
```

Space follows `n + √n (scan line) + 2√n (CR)` for line-SAM, timesteps are
magic-bound at `≈ T-count × period` for one factory, and volume is their product.

## Floorplan schematic

```bash
python experiments/floorplan_diagram.py -n 36   # -> figures/floorplan-schematic.pdf
```

Renders the cell-level layout (data cells, scan cell / scan line, CR, MSF, ports)
for point-SAM and line-SAM, mirroring the reference's Fig. 10. Available
programmatically via `lsqca.viz.draw_floorplan`.

## Reproducing the figures

```bash
python -m experiments.runner            # populate experiments/results.json
python experiments/fig13_cpi.py         # CPI bars, factory counts 1/2/4
python experiments/fig14_hybrid.py      # density vs overhead, hybrid sweep
python experiments/fig15_select.py      # SELECT scaling (add --widths 21 41 61 81 101)
```

Figures are written to `figures/` as PDF + PNG.

## How the timing model works

Each instruction's cost splits into three channels:

- **compute**: CR operations (`HD`=3, `PH`=2, lattice-surgery measurement=1
  beat) and the in-place part of in-memory operations follow logical-operand
  dependencies.
- **memory**: the *seek* (moving the scan cell / shifting a row into the scan
  line) charged by an in-memory op, and the expensive *port move* (sliding a
  data cell to the CR port) charged by `LD`/`ST`. Charged to the target SAM
  bank; banks overlap; locality makes repeated nearby access nearly free.
- **magic**: `PM` waits for a distilled magic state. Distillation runs in the
  background, so a `PM` stalls only when the buffer is empty.

The scheduler visits instructions in source order and assigns each instruction
its earliest legal start time. Instructions with disjoint operands may overlap;
each SAM bank serializes its own accesses. The conventional baseline uses the
same dependency schedule with zero-cost memory access.

### Latency models

Each SAM carries the dynamic state its hardware actually has, and a seek is
charged from that state (not a worst-case constant):

- **Point-SAM** — one roaming scan cell. Its position is the seek state; reaching
  a target costs the Chebyshev distance from there. A port move (`LD`/`ST`) costs
  `W + H + 6·min(W,H) + 5·|W−H|` beats (`4`/`3` instead of `6`/`5` once a load has
  freed a second empty), ~7–8·√n worst case. Density `n / (n + n_banks + 6)` → ~1.0.
- **Line-SAM** — a full scan-line column adjacent to every row. The seek state is
  *per row*: which column is currently shifted onto the line. Reaching `(r,c)`
  costs the incremental shift `|c − aligned[r]|`, so sequential/repeated access
  along a line is nearly free (the design's spatial-locality advantage); a load
  then transports vertically to the CR port, ~0.5·√n worst case. Density
  `n / (n + n_banks·√n + 2·√n)`. Because line keeps per-row state while point has
  a single roaming cell, line's in-memory latency is ≤ point's on every
  benchmark, matching the paper's "line trades a little density for lower
  latency."
- **Conventional** — 50% density, zero access cost.
- **Hybrid** — a fraction `f` of the hot qubits live in a conventional region
  (unit-time), the rest in SAM; `f` sweeps the density/overhead frontier.

## Reproduction boundary

The paper specifies operation latencies, locality-aware stores, bank and factory
counts, a 15-beat factory period, and a `2n` magic-state buffer. It does not
publish scheduler pseudocode, exact CNOT microcode, initial buffer occupancy,
or constants omitted from the point-SAM latency approximation. This simulator
uses source-order ASAP scheduling and loads the faster CNOT operand into CR.
These assumptions make results reproducible within this package, but they do
not establish bit-for-bit equivalence with the authors' private simulator.

## Tests

```bash
pytest
```

## Benchmarks

`benchmarks/qasmbench/` holds circuits from
[QASMBench](https://github.com/pnnl/QASMBench) (Li et al., ACM TQC 2023). The
paper's GHZ (400) and multiplier (127) instances are not in current QASMBench;
the nearest available sizes (`ghz_n255`, and `multiplier_n400` for the density
headline) are used and noted.

## License

MIT.
