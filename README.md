# FlexLS artifact

Artifact of the ASPLOS 2027 paper "FlexLS: Dynamically Reconfigurable Lattice Surgery via Hardware-Compiler Co-Design". The code calls the system RushHour, which is the same system as FlexLS.

On x86-64 Linux with Nix (or with Docker, see [START_HERE.md](START_HERE.md)):

```sh
git clone https://github.com/nathanieltornow/flexls-artifact
cd flexls-artifact
nix develop
./reproduce.sh smoke                      # build and test everything, ~4 min on 4 cores
make figures FIG_DIR=reproduced/figures   # all data figures and tables, ~1 min
./reproduce.sh claims                     # recompile 13 circuits and explain the results, ~25 min
```

- [START_HERE.md](START_HERE.md) explains the setup, each command, and the licenses.
- [ARTIFACT.md](ARTIFACT.md) maps every figure, table, and claim to its command.

The rest of this file documents the compiler.

## RushHour

Lattice-surgery compiler for fault-tolerant quantum circuits.

Takes a Clifford+T QASM file and a chip description, emits a sequence
of patch-grid operations (allocations, reconfigurations, CNOT merges, magic
cultivations, T consumptions). The compiler picks a tight patch layout for the
circuit, reserves a dedicated cultivation row when the chip has room, and
schedules gates through a reconfigurable slide corridor solved as a two-array
completion problem. Inputs must already be in the Clifford+T basis
(`h/x/z/s/sdg/t/tdg/cx`); `rz`, `ccx`, and other gates are rejected —
decompose upstream (e.g. with a gridsynth-based tool).

A FLASQ-style failure-budget model scores compiled programs to a per-shot
`t_success_s`. Compiled programs use a stable JSON schema (`rushhour/v2`) so
external compilers can emit them and be scored through the same pipeline.

## Build

Enter the pinned toolchain first: `nix develop`.

```
make            # cargo build --release + baselines (below)
make check      # format, lint, and test the compiler
make test       # cargo test --release (the only first-party test suite)
```

Baselines and figures (need Python 3.11+, `uv`, and — for liblsqecc —
CMake and a C++ compiler):

```
make baselines       # liblsqecc slicer (CMake) + the Python bench env
make test-baselines  # each reimplemented baseline's suite, own venv
make figures         # regenerate every figure/table from benchmarks/data/
                     # (FIG_DIR=<dir> to write elsewhere)
make verify          # prove the committed CSVs still reproduce the paper's
                     # numbers and tables (byte-for-byte, benchmarks/reference/)
make data            # regenerate benchmarks/data/ itself (CPU-days; see below)
./reproduce.sh       # all of the above with a PASS/FAIL per step (see ARTIFACT.md)
```

The pure-Python baselines (DASCOT, LSQCA, O3LS, PureMagic) need no build:
their drivers import them from `external/` and take dependencies from the
bench env. Baseline tests that load upstream datasets not vendored here
(QASMBench, PureMagic's circuit set) skip themselves.

## Entry points

The crate is a library; the executable surfaces are examples:

| example | purpose |
|---------|---------|
| `compile` | compile one QASM file into a `rushhour/v2` program: `cargo run --release --example compile -- <circuit.qasm> --region NxM [-o program.json]` |
| `rushhour_sweep` | compile + price every (data rectangle × d) operating point of a suite's circuits, one CSV row each: `cargo run --release --example rushhour_sweep -- <manifest.toml> <out.csv>` |
| `eval_artifacts` | re-score pre-built external-compiler artifacts (e.g. DASCOT, SCMR) under the same manifest: `cargo run --release --example eval_artifacts -- <manifest.toml> <out.csv> <artifact-dir>` |
| `flasq_sweep`, `flasq_invariants` | the FLASQ-bound side: floor operating points and per-circuit invariants |
| `litinski_sweep` | Litinski block designs priced through the same model |
| `taco_reduced_compile` | compile the TACO-transpiled circuit set |

`CIRCUIT_ROOT` overrides the manifest's circuit directory (e.g. to point the
sweep at the CX+T decompositions).

## Crate layout

```
src/
├── lib.rs
├── arch.rs        physical/logical arch (chip dims, tile pitch 2(d+1))
├── artifact.rs    rushhour/v2 JSON schema (save / load / replay)
├── ler.rs         FLASQ failure-budget model + ler_from_exposure
├── flasq.rs       FLASQ bound estimator (floor side of the comparison)
├── eval.rs        schedule metrics (lattice extent, exposure entry points)
├── optimize.rs    operating-point search helpers
├── qasm.rs        Clifford+T frontend (h/x/z/s/sdg/t/tdg/cx; rejects the rest)
├── twoarray.rs    linear-time two-array completion solver
├── util.rs        chip-fit helpers
├── viz.rs         SVG timeslice renderer
├── ir/            logical + physical ops, Dag, LatticeState, certify
├── compile/       the four-pass pipeline
│   ├── driver.rs       Pipeline: arch → layout → placement → routing
│   ├── arch.rs         grid bound from chip dims + distance
│   ├── layout.rs       floorplan passes (data region + free structure)
│   ├── placement.rs    qubit-to-slot binding strategies
│   ├── routing.rs      gate realization + scheduling + lowering
│   ├── reconfigurer.rs Reconfigure planning
│   └── machine.rs, frontier.rs, schedule.rs, grid.rs, geometry.rs
└── bench/
    ├── manifest.rs     TOML schema for benchmark suites
    └── sweep.rs        d-sweep over one (circuit, chip)

benchmarks/             Python harness: suite/ (paper.toml + circuits), run/, plot/, baselines/, data/
external/               Vendored baseline compilers (see external/README.md)
figures/                Plot output
```

## Compile pipeline

A compile runs four passes wired by `compile::driver::Pipeline`:

1. **Architecture** resolves the target into a patch-grid bound — a fixed
   `n × m` grid at distance `d` (from physical-qubit dimensions at tile
   pitch `2(d+1)`), or an unbounded target that reports what it used.
2. **Layout** carves the floorplan inside the bound: the dense
   `data_n × data_m` register rectangle plus the free structure the layout
   selector asks for (corridor, spacing).
3. **Placement** binds logical qubits to slots in the data rectangle.
4. **Routing** walks the circuit DAG and serves each gate, choosing per gate
   the cheapest realization by completion time (corridor merge, Bell-pair
   teleportation, patch rotation), allocating cultivation cells, and
   planning `Reconfigure` slides when gates cannot otherwise be served.

Every compile is bracketed by validation: the emitted ops are replayed
against `LatticeState` and translation-validated against the source circuit
(`ir::certify`) as part of the compile path, not as an offline check.

## Benchmarks and figures

`benchmarks/suite/paper.toml` is the manifest of the evaluation suite (35
frozen Clifford+T circuits, plus CX+T and TACO-reduced variants; see
`benchmarks/suite/README.md`). Baseline drivers live in `benchmarks/run/`,
their outputs in `benchmarks/data/`, and `make figures` regenerates every
figure and table from those CSVs. Standalone sensitivity studies that reprice
the same CSVs live in `benchmarks/experiments/`, alongside the
pre-registrations of the two that needed one. `ARTIFACT.md` maps every paper
claim to the command that reproduces it and states what each one costs.

## Reproducing the data

Figures and tables reproduce from the committed CSVs alone (`make
figures`), and `make verify` proves those CSVs still yield the paper's
numbers. The CSVs themselves regenerate with `make data`, or one system at
a time with `make data-<system>`; every target writes exactly one file into
`benchmarks/data/`, named for the system (`benchmarks/data/README.md` lists
them). Run `make all` first. The sweeps are compute-heavy: the paper's runs
used a 384-core server, a one-hour per-circuit timeout, and 4 GB per job.

| target | writes | how |
|---|---|---|
| `data-rushhour` | `rushhour.csv` | `rushhour_sweep` six times: the base run, the CX+T decompositions (`CIRCUIT_ROOT`), the two-round walking rate (`RUSHHOUR_RECONF_ROUNDS=2`), and one ablation switch each (`RUSHHOUR_STATIC`, `RUSHHOUR_NO_TELEPORT`, `RUSHHOUR_NO_LOOKAHEAD`); arms `base`, `cxt`, `reconf2`, `static`, `no_teleport`, `no_lookahead` |
| `data-invariants` | `invariants.csv` | `flasq_invariants`: the per-circuit FLASQ bound inputs |
| `data-litinski` | `litinski.csv` | `litinski_sweep`: the block designs priced through the same model |
| `data-lsqca` | `lsqca.csv` | `run_lsqca`: point banks 1/2, line banks 1/2/4, factories 1/2/4, 15-beat distillation |
| `data-o3ls` | `o3ls.csv` | `run_o3ls` at `alpha_e` 0.1, 0.2, and 0.3, a 5-board ladder each, pooled |
| `data-taco` | `taco.csv`, `taco_legacy.csv` | `run_taco`: the supply-aware pricing, and the legacy reconstruction that calibrates against the published table (different columns, so a second file) |
| `data-liblsqecc` | `liblsqecc.csv` | `run_liblsqecc`, the `compact_no_clogging` layout at `--disttime 2` |
| `data-dascot` | `dascot.csv` | `run_dascot_artifacts` on the CX+T circuits, one trial per circuit and layout, each scored by `eval_artifacts` through the RushHour pipeline; arms `compact`, `sparse` |
| `data-puremagic` | `puremagic.csv` | the artifact replay under reaction-exact semantics (`benchmarks/puremagic-replay/`); arms `w1`, `winf`, and one `w<omega>_c<cycles>` per cultivation-occupancy re-simulation |
| `data-no-pbc` | `rushhour_no_pbc.csv` | `analysis/no_pbc_replay.py`, priced from the committed data |

The recorded Linux validation reproduced every file exactly except
`dascot.csv`. DASCOT stops its search at a wall-clock limit, so its results
vary between runs. `ARTIFACT.md` describes that variation and platform
support.
A system swept under several configurations keeps every sweep in its one
file, with the sweep's name in a trailing `arm` column; readers select an
arm through `plot_paper_pareto.rows(system, arm)`. Per-arm sweep outputs
are kept under `benchmarks/sweeps/` (untracked) and merged by
`benchmarks/run/combine_arms.py`.

Variables: `SUITE` (manifest, default `benchmarks/suite/paper.toml`),
`DATA_DIR`, `SWEEPS`, `JOBS`, `TIMEOUT`. `make figures DATA_DIR=<dir>` and
`make verify DATA_DIR=<dir>` read a regenerated directory instead of
`benchmarks/data/`, and `benchmarks/run/compare_data.py <dir>` compares it
with the shipped data row by row. `benchmarks/suite/smoke.toml` is the paper's
manifest over one 16-qubit adder that every baseline routes within its
budget, for exercising the whole path in minutes without touching the
shipped data:

```
make data SUITE=benchmarks/suite/smoke.toml DATA_DIR=/tmp/smoke/data SWEEPS=/tmp/smoke/sweeps TIMEOUT=120
```

`TIMEOUT` (default 3600 s, the paper's budget) caps each DASCOT trial and
liblsqecc slice.

`data-puremagic` and `data-no-pbc` rebuild from committed intermediates and
ignore `SUITE`; the full PureMagic replay is described in
`benchmarks/puremagic-replay/README.md`.

### TACO-reduced circuits

`benchmarks/suite/circuits_taco_reduced/` (the transpiler-in-front
ablation) is generated by `benchmarks/run/export_taco_reduced.py` and
compiled by the `taco_reduced_compile` example.
