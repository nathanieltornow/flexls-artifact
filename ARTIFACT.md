# Artifact guide

This is the artifact of the FlexLS paper. The code calls the system RushHour,
and both names mean the same system. It includes a Rust lattice-surgery compiler and a Python experiment
harness. The harness compares RushHour with six baselines. This guide maps
paper figures, tables, and claims to reproduction commands. It gives the
resources for figure generation and experiment regeneration.

`START_HERE.md` gives the setup and first-run commands. `README.md` documents
the compiler. This file documents reproduction.

## Requirements

Everything is driven from a pinned Nix dev shell:

```
nix develop        # flake.lock pins the toolchain; nix-shell for non-flake users
```

It supplies Rust, Cargo, Python 3.11, uv, CMake, and GCC. `flake.lock` selects
the toolchain versions. Without Nix,
install those and use the same commands; `Cargo.lock` and `uv.lock` pin the
library versions either way.

Network access supplies the Nix toolchain, Rust crates, and Python packages.
The PureMagic Python tests require Python 3.12, which the Nix shell includes. No step fetches data:
the 35 benchmark circuits, the six baseline compilers, and every CSV the plots
read are committed under `benchmarks/suite/`, `external/`, and
`benchmarks/data/`.

Measured on one x86-64 Linux node (the numbers below are wall-clock on a
384-core machine with the CPU time next to it, so a laptop sees the CPU time
divided by its own core count):

| step | wall | CPU | peak RSS |
|---|---|---|---|
| `cargo build --release` (cold) | 15 s | 67 s | — |
| `cargo test --release` | 19 s | 167 s | — |
| `make baselines` (liblsqecc + bench env) | 20 s | 83 s | — |
| `make test-baselines` | 39 s | 57 s | — |
| `make figures` | 31 s | 48 s | 240 MB |
| `make verify` | 33 s | — | — |
| `make data` on `smoke.toml`, `TIMEOUT=120` | 55 s | — | — |

The source snapshot occupies about 346 MiB before compression. Build output,
Python environments, and the Nix toolchain need additional disk space.
Allow at least 2 GB of RAM for the checks above. Full sweep regeneration
needs more memory, as described below.

## One command

```
./reproduce.sh quick        # build, test, figures and tables against the reference   (~3 min)
./reproduce.sh smoke        # + every data producer on one circuit, rows checked      (~5 min)
./reproduce.sh claims [DIR] # 13 circuits recompiled, checked, and explained            (~25 min on 4 cores)
./reproduce.sh full [DIR]   # + every CSV regenerated on the paper suite, checked     (CPU-days)
./reproduce.sh check DIR    # the checks of `full` on a directory regenerated earlier
```

Run these commands inside `nix develop`. Each step prints PASS or FAIL with
its wall time. `full` and `check` compare every regenerated file with
the shipped one row by row (`benchmarks/run/compare_data.py`, wall-clock
columns set aside), then rebuild the figures from the regenerated data and
compare the tables and numbers macros with `benchmarks/reference/`. What
that guarantees, measured on one full regeneration (344 minutes on a
384-core node):

- Ten of the eleven data files reproduce exactly: every row of the RushHour
  sweep (259,620 rows over six arms), the FLASQ invariants, Litinski, LSQCA,
  O3LS, both TACO files, liblsqecc, PureMagic and the no-PBC arm.
- DASCOT does not. It is an anytime search cut off by a wall-clock alarm
  (`external/dascot/dascot.py` gives mapping half the budget and routing the
  rest), so its result depends on how far the search got when the alarm
  fired, not on its seeded RNGs: three seed-0 runs of `qft_n24` gave 2664,
  2737 and 2741 routing steps, and a fixed `PYTHONHASHSEED` changed nothing.
  The number of circuits it finishes within the one-hour budget likewise
  depends on the machine's load (16 in the shipped data, 21 on an idle node). With DASCOT held at its shipped file, every
  table and every macro but the wall-clock ones regenerate byte for byte;
  with DASCOT re-routed, the macros that move are exactly the ones
  `benchmarks/reference/variable-macros.txt` lists as DASCOT-derived, by
  up to 15%.

A second full regeneration of this package (347 minutes on the same kind of
node) gave the same outcome. DASCOT finished 21 circuits instead of 16, so its
median minimum chip moved from 3.5x to 4.0x of RushHour's. This is the upper
end of the paper's 1.2-3.5x range. RushHour's median speedup over DASCOT
moved from 3.2x to 3.0x. The compile time changed as well, from a
median of 2.2 s to 2.4 s and from 58 s to 104 s at the 99th percentile.

The sections below are the same steps, one at a time.

## Which run shows what

| run | what is computed on your machine | what comes from the recorded data |
|---|---|---|
| `make figures` | the figures, tables, and numbers of the paper | the results of all systems |
| `smoke` | all systems on one 16-qubit adder | the PureMagic simulations |
| `claims` | RushHour on 13 circuits, about 14,000 operating points | the baselines and the FLASQ bound |
| `full` | all systems on all 35 circuits, with all ablations | the PureMagic simulations |

`claims` is the shortest run that tests the paper's main claims with fresh
results. It uses the smallest circuit of each of the 13 benchmark families
(`benchmarks/suite/claims.toml`). The full run takes CPU-days because it
compiles each circuit about a thousand times, once per layout and placement,
and repeats this for six sweeps.

## Platform support

The paper measurements and full regeneration use x86-64 Linux. Compiler
tests, baseline tests, and reference-table checks also pass on Apple Silicon
macOS. Fresh macOS measurements differ from the supplied results in 16 of
4890 RushHour rows for the smoke circuit. The cause needs investigation.

## Compile and test

Build the compiler, run its test suite, and regenerate one figure.

```
nix develop
cargo build --release
cargo test --release
```

197 tests, no ignored or feature-gated ones. Two of them are the exhaustive
one-round-reconfiguration checkers behind the paper's reachability lemma;
run them alone to see what they cover:

```
cargo test --release every_slide_reshape -- --nocapture
```

`every_slide_reshape_realizes` replays every reshape between every pair of
valid two-array configurations up to 3x3 against `LatticeState` and asserts
each qubit lands on target. `every_slide_reshape_packs_into_one_tick` checks
the stronger claim up to 5x5 — 477 configurations, 227,529 ordered pairs —
asserting one `Reconfigure` tick whenever anything moves and none otherwise;
`--nocapture` prints the per-lattice tick histogram.

Compile one circuit end to end (the compiler certifies every program it
emits, so a successful compile is also a validation run):

```
cargo run --release --example compile -- \
    benchmarks/suite/circuits/ftcb_hhl_n12_s0.qasm --region 4x4 -o /tmp/hhl.json
```

It prints the gate counts, makespan, and op mix to stderr in under a second.

Then one figure, from the committed CSVs:

```
uv sync --frozen --group bench
cd benchmarks/plot && FIG_DIR=/tmp/fig \
    uv run --frozen --group bench python plot_paper_eval.py
```

## Full reproduction from the committed CSVs

```
make figures FIG_DIR=<dir>     # defaults to figures/
```

31 seconds, 240 MB, no arguments needed. It runs the five generator programs
and writes every generated paper asset as `.pdf` + `.png` (figures) or `.tex`
(tables and `numbers.tex`) into `FIG_DIR`. The output is deterministic:
rerunning against the same CSVs reproduces byte-identical tables.

`make verify` runs the same generators into a scratch directory and compares
the numbers macros and every table byte for byte with `benchmarks/reference/`,
the copies the paper was built from; with `PAPER_DIR=<paper checkout>` it also
checks the paper's own `numbers.tex` against the data.

`make baselines` is *not* a prerequisite for figures — it builds the baseline
compilers, which only the CSV-regeneration path needs.

## Claims-to-artifacts map

Every row below is produced by `make figures` from `benchmarks/data/`; the
"generator" column names which program inside that target writes it, for
running one in isolation.

| paper asset | claim it carries | generator |
|---|---|---|
| `intro-limitations` | the field as suite-median frontier curves: each published design sits far from the FLASQ bound over a short stretch of the chip-size axis, and below the smallest chip any of them fits only RushHour runs | `benchmarks/plot/plot_intro.py` |
| `summary-table.tex` | per-system medians vs RushHour: min chip 1.2–3.5x, time to a successful shot at matched qubits 2.2–9.2x (0.9x for PureMagic), qubits at matched time 1.3–5.8x, logical volume, qubit-seconds 2.8–13x, geomean FLASQ gap | `plot_paper_eval.py` |
| `advantage` | 1.2–3.5x smaller minimum feasible chip; suite completed at 1.8x the physical minimum against the best baseline's 2.1x; median gap to the best feasible result never above 1.2x; best feasible baseline pays a median 2.3x the qubit-seconds at 2x the minimum | `plot_paper_eval.py` |
| `family-regimes` | per benchmark family, the median member's speedup over the best feasible baseline across chip budgets, and the budget range where only RushHour runs | `benchmarks/plot/plot_family_regimes.py` |
| `frozen` | freezing reconfiguration removes a median 46% of operating points (up to 98%); none survive below 1.5 tiles/qubit and only 9% at 1.5–3. The sweep skipped 107 layouts of `ising1d_n100` that compile without a reshape and counts them as removed. With them restored, the values are 44% and 79% (`make revision`, `frozen_corrected`) | `plot_paper_eval.py` |
| `hiding-dynamism` | schedules within 1.1x of the dependency floor from five tiles/qubit; 97% of CNOTs teleported and 1.5–8 magic states cultivating at once | `plot_paper_eval.py` |
| `error-budget` | per-shot error composition across the frontier (idle/magic/merge/reaction/motion) | `plot_paper_eval.py` |
| `pareto-duo` | one RushHour architecture spans the whole space-time frontier and reaches chips no static design fits | `plot_paper_pareto.py` |
| `cost-overview` | cheapest system on 8 of 13 benchmark families and within 2% on two more; 4.8x from the FLASQ bound in qubit-seconds, against 13x for the next bound-priced design | `plot_paper_eval.py` |
| `compile-cdf` | half of all compiles finish within 2.2 s and 99% within a minute | `plot_paper_eval.py` |
| `sensitivity-table.tex` | headline aggregates re-priced over reaction time, physical error rate, and motion penalty | `plot_paper_eval.py` |
| `dynamism-table.tex` | reshape rate and motion share against layout headroom | `plot_paper_eval.py` |
| `policies-table.tex` | no-teleport and no-lookahead ablations vs the full compiler | `plot_paper_eval.py` |
| `benchmarks-table.tex` | the evaluated suite | `plot_paper_eval.py` |
| `numbers.tex` | every quantitative claim of the paper as a `\newcommand`, each preceded by the convention behind it and its unrounded value | `benchmarks/plot/emit_numbers.py` |

The generators emit exactly the assets the paper includes; nothing else is
written.

`emit_numbers.py` doubles as the drift check between the data and the prose:

```
uv run --frozen --group bench python benchmarks/plot/emit_numbers.py \
    --check <paper-dir>
```

It recomputes every value, pulls the numeric literals out of the paper's live
`.tex` sources, prints computed value against printed value per macro, lists
the prose numbers no macro covers, and exits non-zero on a mismatch.

Claims that are checks rather than plots:

| claim | artifact |
|---|---|
| one-walk reachability holds for every configuration pair up to 5x5 | `cargo test --release every_slide_reshape -- --nocapture` |
| every compiled program replays and translation-validates against its source circuit | `ir::certify`, on the compile path — every compile in the sweep is a check |
| pessimizing cultivation error to the idle-tile rate keeps all 35 circuits feasible, moves the minimum chip by at most 1.12x (median 1.00x, one circuit), and costs four frontier points | `uv run --frozen --group bench python benchmarks/experiments/pmag_pessimization.py` |
| granting every baseline its infeasible operating points still leaves the best one a median 12x behind where RushHour is the only feasible system | `uv run --frozen --group bench python benchmarks/experiments/epsilon_grant.py` |
| RushHour's median matched advantage over TACO never falls below 1.77x under any favorable assumption | `uv run --frozen --group bench python benchmarks/experiments/taco_fairness.py --summarize-only` |

The three experiment scripts read the committed CSVs, take seconds, and print
their conclusion. `taco_fairness.py` without `--summarize-only` re-runs the
seven sensitivity arms (~30 minutes at `--jobs 32`); its pre-registration is
`benchmarks/experiments/prereg-taco-fairness.md`.

## Revision experiments

`make revision` recomputes the experiments that the paper's revision adds and
prints one table per script. `make verify-revision` also compares them with
`benchmarks/revision/expected/`. Both take about one minute and read the
supplied CSVs.

| script in `benchmarks/revision/` | result |
|---|---|
| `budget_target.py` | speedup when every design must reach the same success probability (> 1/e, 0.9, 0.99) |
| `slow_cult.py` | speedup when cultivation is 1.7–8.5x slower for RushHour alone. RushHour leads throughout at 1.5x the physical minimum. At 2x it leads up to 3x slower cultivation, and at 3x it has no lead |
| `breakdown_all.py`, `breakdown_by_budget.py` | speedup split into code distance, logical rounds, and retries, and speedup and smallest chip per design |
| `corridor_ablation.py` | speedup from spare tiles, with `corridor_only.csv` as the arm without them |
| `best_feasible_all.py`, `coverage.py` | speedup and smallest chip per circuit across the hardware settings |
| `frozen_corrected.py` | the reconfiguration ablation with the skipped layouts restored |

Two of these results need the compiler to regenerate their inputs:

```
make scaling                                  # up to 1,000 qubits, 10^6 T gates (1-2 hours)
RUSHHOUR_CORRIDOR_ONLY=1 cargo run --release --example rushhour_sweep -- \
    benchmarks/suite/paper.toml corridor_only.csv        # CPU-days
```

`benchmarks/revision/scaling.csv` holds the scaling result recorded on the
384-core server. Makespans
and reshape counts are deterministic, and compile times depend on the machine.

## Regenerating the CSVs (optional, CPU-days)

`make data` regenerates the experiment CSV files in `benchmarks/data/`.
`make data-<system>` regenerates one system's results. `README.md` lists
these targets in its data reproduction section.

Run `make all` first (release build plus the baseline compilers). Then, for
example, the RushHour operating-point sweep and its five arms:

```
make data-rushhour
```

The sweep compiles every (data rectangle x code distance) operating point of
every circuit and is embarrassingly parallel over rectangles. One 12-qubit
circuit alone costs 540 operating points and 2,100 CPU-seconds; the suite runs
to 100 qubits and the ablations repeat it three more times, which is where the
CPU-days come from. The paper's runs used a 384-core server, a one-hour
per-circuit timeout, and 4 GB per job.

To exercise the path cheaply, `benchmarks/suite/smoke.toml` is that manifest
over the single 16-qubit adder `cdkm_n16`, which every baseline routes within
its budget (DASCOT exhausts its one-hour budget on `hhl_n12`):

```
make data SUITE=benchmarks/suite/smoke.toml DATA_DIR=/tmp/smoke/data SWEEPS=/tmp/smoke/sweeps TIMEOUT=120
```

`TIMEOUT=120` caps the DASCOT trial that the paper gives an hour per circuit.

### The PureMagic rows

`puremagic.csv` does not come from a `benchmarks/run/` driver: its rows are
produced by replaying the released
PureMagic artifact (downloaded by `benchmarks/puremagic-replay/fetch_puremagic.sh`) under RushHour's own reaction-exact semantics, so both
systems pay reaction time by the same rule. The pipeline, its committed
intermediates, and the exact transpiled programs it replays live in
`benchmarks/puremagic-replay/` (see its `README.md`); the committed
`replay.csv` lets `make data-puremagic` rebuild the shipped file in seconds,
while the full 1,890-run replay costs a few node-hours.
