# Run the FlexLS artifact

This is the artifact of the ASPLOS 2027 paper "FlexLS: Dynamically Reconfigurable Lattice Surgery via Hardware-Compiler Co-Design". The code calls the system RushHour. FlexLS and RushHour are the same system.

RushHour compiles fault-tolerant quantum circuits into lattice-surgery schedules. This package includes the compiler, benchmark circuits, comparison systems, recorded results, and figure generators.

Run all commands from the package directory unless a command changes the directory. The commands below work from an extracted archive without Git history.

## Set up the environment

The paper experiments ran on x86-64 Linux. Nix supplies the toolchain through `flake.nix` and pins its versions through `flake.lock`. The first setup needs network access to download tools and dependencies.

```sh
nix develop
```

Run the remaining commands inside that shell. Keep `Cargo.lock`, `uv.lock`, and `flake.lock` unchanged when you reproduce the supplied results.

Docker is an alternative to a local Nix installation. The image contains the same pinned toolchain:

```sh
docker build -t flexls-artifact .
docker run -it --rm flexls-artifact
```

The second command opens a shell in which all commands below work.

Without Nix or Docker, provide Rust, Cargo, Python 3.11, uv, CMake, Make, and a C++ compiler. The lockfiles still select the Rust and Python libraries. The historical timings in `ARTIFACT.md` describe the paper's Linux server.

The PureMagic Python test suite requires Python 3.12, which the Nix shell and the Docker image include. Without them, uv downloads it if it is missing.

## Compile one circuit

```sh
mkdir -p reproduced/example
cargo run --locked --release --example compile -- \
    benchmarks/suite/circuits/ftcb_hhl_n12_s0.qasm \
    --region 4x4 -o reproduced/example/hhl.json
```

The compiler writes the schedule to `reproduced/example/hhl.json`. It prints gate counts and schedule metrics to the terminal. The compiler validates the emitted schedule against the input circuit.

Inputs use the Clifford+T gate set: `h`, `x`, `z`, `s`, `sdg`, `t`, `tdg`, and `cx`. Decompose other gates before compilation. The `--region` argument gives the patch-grid dimensions.

## Reproduce the paper figures

```sh
make figures FIG_DIR=reproduced/figures
make verify
```

These commands use the supplied result files in `benchmarks/data`. The first command writes figures, tables, and numerical macros to `reproduced/figures`. The second command compares generated tables and numerical macros with `benchmarks/reference`.

`ARTIFACT.md` maps each paper figure and claim to its generator. Figure fonts depend on the fonts available on your machine. The numerical comparison checks the tables and macros.

## Reproduce the revision experiments

```sh
make verify-revision
```

This command recomputes the tables that the paper's revision adds and compares them with `benchmarks/revision/expected`. It takes about one minute and uses the supplied results.

## Test the compiler and experiment pipeline

```sh
RAYON_NUM_THREADS=4 JOBS=4 bash ./reproduce.sh smoke
```

This command builds the compiler and comparison systems. It runs their tests and checks the paper tables. It then runs the experiment pipeline on the 16-qubit adder in `benchmarks/suite/smoke.toml`. Each step reports `PASS` or `FAIL` with a log path.

`RAYON_NUM_THREADS` limits Rust worker threads. `JOBS` limits Python worker jobs. The smoke run uses temporary output directories and preserves the supplied result files.

DASCOT uses a wall-clock search budget, so its results can vary between machines and runs. The comparison tools account for that variation. PureMagic and the no-PBC calculation use supplied intermediate results during this test.

`ARTIFACT.md` describes platform support and the comparison criteria for regenerated measurements.

## Check the main claims with fresh results

```sh
./reproduce.sh claims
```

The smoke test above compiles one small circuit. This command goes further. It recompiles 13 of the paper's 35 circuits, the smallest of each benchmark family, with the same chip layouts and code distances as in the paper. It takes about 25 minutes on 4 cores.

It then prints a report in three parts:

1. **Same results?** Every recompiled row must be identical to the recorded one. Only compile times may differ.
2. **Space.** For each circuit, the smallest chip that RushHour needs, next to the smallest chip of the best baseline.
3. **Time.** For each circuit, how much faster RushHour is than the best baseline on a chip of the same size.

Each part explains how to read its numbers and gives the paper's value for comparison. The report also shows the circuits on which RushHour has no advantage. The baselines come from the recorded results, because rerunning them takes much longer. The report is saved in `reproduced/claims/report.txt`.

## Repeat the paper experiments

```sh
RAYON_NUM_THREADS=4 JOBS=4 bash ./reproduce.sh full reproduced/full
```

This command writes regenerated results and comparison figures under `reproduced/full`. Full regeneration can take several CPU-days. The paper used a 384-core Linux server, a 3600-second per-circuit timeout, and 4 GB per worker job.

Choose the worker counts for your available memory and CPU cores. Start a long run in a terminal session that survives disconnection. `README.md` lists targets for running each comparison system separately.

The full command rebuilds PureMagic results from the supplied replay intermediate. To repeat the underlying PureMagic simulations, follow `benchmarks/puremagic-replay/README.md`. That guide includes the extra source build and simulation commands.

## Read and extend the code

| Path | Contents |
| --- | --- |
| `src/compile` | Architecture, layout, placement, and routing passes. |
| `src/twoarray.rs` | The two-array solver for patch reconfiguration. |
| `src/artifact.rs` | The JSON schedule format. |
| `src/ler.rs` | The failure-budget model. |
| `examples` | Compiler and parameter-sweep entry points. |
| `tests` | Compiler integration tests and reconfiguration checks. |
| `benchmarks/suite` | Frozen circuits and experiment manifests. |
| `benchmarks/run` | Comparison drivers and data checks. |
| `benchmarks/plot` | Figure, table, and numerical-macro generators. |
| `benchmarks/reference` | Expected tables and numerical macros. |
| `external` | Comparison-system source copies and provenance notes. |

`README.md` describes the compilation passes and command options. `ARTIFACT.md` describes experiment settings, measured resource use, and expected variation.

If a command fails, keep its complete log and record your operating system and tool versions. Include the package filename when you report the problem.

## Licenses

RushHour is under the Apache License 2.0 (`LICENSE`). The bundled software keeps its own terms, which are in the directories below.

| Path | Origin | License |
| --- | --- | --- |
| `benchmarks/suite` | FTCircuitBench, MQT Bench | BSD 2-Clause, MIT (`NOTICE.md`) |
| `external/dascot` | DASCOT, from wisq | Apache 2.0 |
| `external/liblsqecc` | liblsqecc | GPL 3.0 |
| `external/taco` | TACO, NWQEC | MIT |
| `external/topols` | TopoLS | Apache 2.0 |
| `external/lsqca`, `external/o3ls`, `external/puremagic` | our reimplementations | MIT |

PureMagic's released code has no license, so it is not included. The recorded PureMagic results are included, and no command in this guide needs its code. `benchmarks/puremagic-replay/fetch_puremagic.sh` downloads it for a repetition of its simulations.
