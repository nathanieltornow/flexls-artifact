"""Baseline LS-compiler shims.

Each baseline module exports:

  - ``measure(circuit, *, artifact_path, timeout, **kwargs) -> dict``
        Runs the upstream tool, writes its raw output as an artifact
        at ``<artifact_path>.<baseline-suffix>``, and returns a tidy
        metrics dict (including ``artifact``: the written path).
  - ``extract(artifact_path) -> dict``
        Reads a saved artifact and re-derives metrics (so we can mine
        new metrics without rerunning the compilers).

Baselines are intentionally independent of the rushhour IR.
See ``benchmarks.baselines._artifact`` for shared I/O helpers and
``benchmarks.extract`` for the bulk re-extraction CLI.
"""
