# TACO Artifact Evaluation Reproduction Guide

This package contains a self-contained copy of the NWQEC codebase with TACO functionality and scripts to reproduce key paper figures.

The artifact focuses on **Clifford reduction** and **gate parallelism** results.

## Tested Platforms

- macOS
- Linux

## Dependencies

- CMake
- C++17 compiler (Clang/GCC)
- Python 3
- Python packages: `numpy`, `pandas`, `matplotlib`
- GMP and MPFR (required by synthesis backend)
  - The build system downloads prebuilt GMP/MPFR when available.

## Quick Start (Recommended)

Run the full artifact pipeline with one command:

```bash
./run_all.sh
```

`run_all.sh` removes `build/`, `data/`, `results/`, and `figures/`, rebuilds NWQEC, and regenerates all target CSVs and PDFs from scratch.

## Manual Build

From artifact root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Reproduce Individual Figures

After building, run any figure script below:

### Fig. 5 — QFT operation-weight distribution

```bash
./plot_fig_5.sh
```

Outputs:
- `results/fig5_qft_op_weight_distribution.csv`
- `figures/fig5_qft_op_weight_distribution.pdf`

### Fig. 14 — QFT gate parallelism

```bash
./plot_fig_14.sh
```

Outputs:
- `results/fig14_qft_gate_parallelism_layers.csv`
- `figures/fig14_qft_gate_parallelism.pdf`

### Fig. 17 — Clifford reduction on benchmark set

```bash
./plot_fig_17.sh
```

Outputs:
- `results/fig17_clifford_reduction_ratios.csv`
- `figures/fig17_clifford_reductions.pdf`

### Fig. 20 — Large QFT benchmark trend

```bash
./plot_fig_20.sh
```

Outputs:
- `results/fig20_large_benchmarks_reduction_ratios.csv`
- `figures/fig20_large_benchmarks.pdf`

### Fig. 21 — Synthetiq comparison

```bash
./plot_fig_21.sh
```

Outputs:
- `results/fig21_synthetiq_compare.csv`
- `figures/fig21_synthetiq_clifford_summary.pdf`

### Fig. 22 — TRASYN comparison

```bash
./plot_fig_22.sh
```

Outputs:
- `results/fig22_trasyn_compare.csv`
- `figures/fig22_trasyn_clifford_summary.pdf`

## Optional Flags and Overrides

- `--force-collect`: force recomputation of data before plotting.

Examples:

```bash
./plot_fig_5.sh --force-collect
./plot_fig_20.sh --force-collect
./plot_fig_21.sh --force-collect
```

- `PYTHON_BIN`: override Python command if needed.

Example:

```bash
PYTHON_BIN='conda run -n qc python' ./plot_fig_17.sh
```

- `CLI_BIN`: override NWQEC binary path if needed.

Example:

```bash
CLI_BIN=/path/to/nwqec-cli ./plot_fig_21.sh
```

By default, figure scripts use `build/nwqec-cli`.

## Directory Notes

- `benchmarks/`: paper benchmark set (used by Fig. 5/14/17)
- `synthetiq/`, `trasyn/`: prior-work benchmark sets (used by Fig. 21/22)
- `scripts/`: helper scripts used by top-level figure scripts
- `data/`: intermediate experiment outputs
- `results/`: generated CSVs
- `figures/`: generated PDFs

## Verify Results

Generated PDF figures in `figures/` can be compared with paper figures.

CSV files in `results/` contain the numerical data used for plotting.
