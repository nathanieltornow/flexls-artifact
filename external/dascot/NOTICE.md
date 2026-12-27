# DASCOT (vendored)

These five modules — `dascot.py`, `sarouting.py`, `sat_scmr.py`,
`phased_graph.py`, `architecture.py` — are extracted **verbatim** from
[qqq-wisc/wisq](https://github.com/qqq-wisc/wisq) at commit `97c12a5`
(2026-03-27), which is licensed under the Apache License 2.0 (see `LICENSE`).

They are DASCOT's complete import closure for the SCMR map-and-route pass. The
rest of wisq (the GUOQ resynthesis JAR, the `synthetiq` synthesis backend, and
the CLI) is unrelated to routing and is not included.

DASCOT: Molavi, Xu, et al., *"Dependency-Aware Compilation for Surface Code
Quantum Architectures"*, arXiv:2311.18042.

Only `__init__.py` (the `route()` entry point) is local to this repository; the
five `.py` modules are unmodified upstream files. Re-extract with:

    git clone https://github.com/qqq-wisc/wisq && git -C wisq checkout 97c12a5
    cp wisq/src/wisq/{dascot,sarouting,sat_scmr,phased_graph,architecture}.py .

## Settings

The simulated-annealing parameters are hard-coded in `dascot.py:run_dascot`
(`τ₀=100, τ_f=0.1/depth, r=1.0/depth` for mapping; `τ₀=10, τ_f=0.1, r=0.1` for
routing). These are the values the authors shipped at `97c12a5`; they differ
slightly from the paper text (which states `r=0.1/d` for mapping). The code is
left verbatim — it is the authoritative DASCOT implementation. Run-level settings
(1 hr timeout per run, 20 trials → mean) match the paper's §6 setup and live in
`benchmarks/run_dascot.py`.

