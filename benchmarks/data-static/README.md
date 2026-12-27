# Static (vendored) benchmark data

This directory contains the supplied input data for the physical error model.

## cultivation_simulation_summary.csv

Magic-state cultivation simulation summary from the FLASQ reference
implementation (Huggins et al. 2025, arXiv:2511.08508), vendored verbatim from
Qualtran PR #1842, `qualtran/surface_code/flasq/data/`. Each row is one
simulated cultivation configuration: physical error rate (`error_rate`),
cultivation distance (3 or 5), the soft gap cutoff, the resulting per-T
cultivation error (`t_gate_cultivation_error_rate`, already doubled from the
S-state `best_estimate` per Gidney-Jones-Shutty Assumption 1), and the
expected spacetime volume per kept state in physical qubit-cycles
(`expected_volume`).

`src/data/cultivation_table.tsv` is derived from this file; regenerate with:

    uv run --with pandas python tools/derive_cultivation_table.py
