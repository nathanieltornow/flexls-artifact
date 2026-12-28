# Reproducing the FlexLS paper

This guide shows how to check each figure, table, and claim of the paper. For the installation, see [START_HERE.md](START_HERE.md).

FlexLS is called RushHour in the code, in the generated figures, and in the output of all commands. Both names mean the same system.

Run all commands inside `nix develop` or inside the Docker container.

## Which command to run

| Command | What it checks | Time |
|---|---|---|
| `./reproduce.sh smoke` | The installation works. It builds everything, runs all tests, and reruns the comparison on one small circuit. | 4 min on 4 cores |
| `make figures FIG_DIR=reproduced/figures` | The figures and tables follow from the recorded results. | 1 min |
| `./reproduce.sh claims` | FlexLS gives the same results on your machine. It recompiles 13 of the 35 circuits and explains how they support the main claims. | 25 min on 4 cores |
| `./reproduce.sh full reproduced/full` | All results can be regenerated. | 6 hours on 384 cores |

We recommend the first three, in this order. The full run is optional. It takes CPU-days because it compiles each circuit about a thousand times, once per chip layout and placement, and repeats this in six sweeps.

The commands differ in what they compute on your machine:

| Command | Computed on your machine | Taken from the recorded results |
|---|---|---|
| `make figures` | figures, tables, and numbers | results of all systems |
| `smoke` | all systems on one 16-qubit adder | PureMagic simulations |
| `claims` | FlexLS on 13 circuits, 14,190 operating points | baselines and FLASQ bound |
| `full` | all systems on all 35 circuits | PureMagic simulations |

## Main claims

| Claim | Where in the paper | How to check it |
|---|---|---|
| Every baseline needs a 1.2–3.5x larger chip than FlexLS. | §8.1, Table 1 | `summary-table.tex`, column "min chip" |
| 86% of the circuits run only with FlexLS on its smallest chip. | §8.1, Figure 10a | `numSoleShare` in `numbers.tex`, and part 2 of the `claims` report |
| On space-constrained chips, FlexLS is a median 2.3–7.2x faster than the best other design. | §8.2, Figures 10b and 12 | `numSpeedupBandLo` and `numSpeedupBandHi` in `numbers.tex`, and part 3 of the `claims` report |
| FlexLS runs at 4.8x from the FLASQ bound. | §8.3, Figure 15 | `summary-table.tex`, column "bound gap" |
| Half of all compilations finish within 2.2 s. | §8.4, Figure 17 | `compile-cdf.pdf` |

The files are in the directory that you pass as `FIG_DIR`. The `claims` report covers 13 circuits, so its medians differ slightly from those of the paper. The report gives both.

## Figures and tables

`make figures` writes all of the following files. Figures 1 and 3–9 are drawings and have no data behind them.

| Paper | File | Content |
|---|---|---|
| Figure 2 | `intro-limitations.pdf` | run time by chip size for each system |
| Figure 10 | `advantage.pdf` | circuits completed, run time, and cost by chip size |
| Figure 11 | `frozen.pdf` | share of operating points that compile without reconfiguration |
| Figure 12 | `family-regimes.pdf` | speedup by chip size for each benchmark family |
| Figure 13 | `hiding-dynamism.pdf` | distance to the dependency floor, and concurrent work |
| Figure 14 | `pareto-duo.pdf` | space–time frontiers of two circuits |
| Figure 15 | `cost-overview.pdf` | qubit-seconds by family, and gap to the FLASQ bound |
| Figure 16 | `error-budget.pdf` | sources of error per shot |
| Figure 17 | `compile-cdf.pdf` | distribution of compile times |
| Table 1 | `summary-table.tex` | comparison with each system |
| Table 2 | `sensitivity-table.tex` | reaction times, error rates, and motion costs |
| Table 3 | `dynamism-table.tex` | how often FlexLS reshapes and rotates |
| Table 4 | `policies-table.tex` | effect of single compiler policies |
| Table 5 | `benchmarks-table.tex` | benchmark circuits |
| Numbers in the text | `numbers.tex` | each number with its definition and unrounded value |

`make verify` regenerates the tables and `numbers.tex` and compares them with `benchmarks/reference/`, the versions used in the paper. They must match exactly. Figures can look slightly different if the font Linux Libertine is not installed.

## Known differences

- **Figure 11.** The recorded experiment skipped 107 layouts of the circuit `ising1d_n100` that compile without reconfiguration, and the figure counts them as failing. With these layouts included, freezing removes a median 44% of the operating points instead of 46%, and at most 79% instead of 98%. `make revision` prints both versions. The final paper will contain the corrected figure.
- **DASCOT.** This baseline stops its search at a time limit, so its results depend on the speed and load of the machine. Its numbers vary by up to 15%. In our last full run it finished 21 circuits instead of 16. This moved the upper end of the range 1.2–3.5x to 4.0x, and the speedup of FlexLS over DASCOT from 3.2x to 3.0x.
- **Compile times.** They depend on the machine. In our last full run, the median was 2.4 s instead of 2.2 s, and the 99th percentile was 104 s instead of 58 s.

All other results are deterministic and must match the recorded ones exactly on x86-64 Linux. On macOS, the tests and the tables pass, but 16 of the 4,890 FlexLS rows of the smoke circuit differ. We have not found the cause.

## Full run

`./reproduce.sh full reproduced/full` regenerates every result file, compares it with the recorded one row by row, and rebuilds the figures and tables from the new files. We ran it on a server with 384 cores, a limit of one hour per circuit for DASCOT, and 4 GB of memory per job. It took 347 minutes. All files matched except the one of DASCOT.

To repeat only the final comparison, run `./reproduce.sh check reproduced/full`.

`make data-<system>` regenerates the results of a single system, for example `make data-rushhour` or `make data-lsqca`. The section "Reproducing the data" in [README.md](README.md) lists all targets.

PureMagic is the only system whose simulations are not repeated by the full run. To repeat them, run `benchmarks/puremagic-replay/fetch_puremagic.sh`, which downloads the code of PureMagic, and follow `benchmarks/puremagic-replay/README.md`.

## Experiments of the paper's revision

The revision of the paper adds the experiments below. `make verify-revision` recomputes them from the recorded results in about one minute and compares them with `benchmarks/revision/expected/`.

| Script in `benchmarks/revision/` | Experiment |
|---|---|
| `budget_target.py` | All systems must reach the same success probability (above 1/e, 0.9, or 0.99). |
| `slow_cult.py` | Cultivation is 1.7–8.5x slower for FlexLS only. FlexLS leads throughout at 1.5x the physical minimum. At 2x it leads up to 3x slower cultivation, and at 3x it has no lead. |
| `breakdown_all.py`, `breakdown_by_budget.py` | The speedup is split into code distance, logical rounds, and retries. |
| `corridor_ablation.py` | FlexLS runs without spare tiles. |
| `best_feasible_all.py`, `coverage.py` | Speedup and smallest chip per circuit for each hardware setting. |
| `frozen_corrected.py` | Figure 11 with the skipped layouts included. |

Two of the inputs come from separate compiler runs. The recorded versions are `scaling.csv` and `corridor_only.csv` in the same directory.

```sh
# Scaling to 1,000 qubits and 10^6 T gates, 1-2 hours
make scaling

# FlexLS without spare tiles on all circuits, about 40 CPU-hours
RUSHHOUR_CORRIDOR_ONLY=1 cargo run --release --example rushhour_sweep -- \
    benchmarks/suite/paper.toml corridor_only.csv
```

## Checks of the method

These commands check assumptions of the design and of the comparison that no figure shows. Each takes seconds, except the first, which also builds the tests.

| Statement | Command |
|---|---|
| Any lattice configuration can be reached from any other in one round, checked for all pairs up to 5x5 patches. | `cargo test --release every_slide_reshape -- --nocapture` |
| A higher error rate of magic states keeps all 35 circuits feasible and enlarges the smallest chip by at most 1.12x. | `uv run --frozen --group bench python benchmarks/experiments/pmag_pessimization.py` |
| If the baselines may exceed the error limit, the best one is still a median 12x slower where only FlexLS is feasible. | `uv run --frozen --group bench python benchmarks/experiments/epsilon_grant.py` |
| The speedup over TACO stays at 1.77x or more under each assumption in favor of TACO. | `uv run --frozen --group bench python benchmarks/experiments/taco_fairness.py --summarize-only` |

The compiler also checks each program that it emits. It replays the program and compares it with the input circuit, so every successful compilation is a validated one.
