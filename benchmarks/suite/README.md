# Benchmark suite

`paper.toml` — the TOML manifest for the operating-point enumeration study.
It is consumed by the rushhour sweep (`examples/rushhour_sweep.rs`, compile +
score across the code-distance range) and by the artifact scorer
(`examples/eval_artifacts.rs`, which re-scores pre-built external-compiler
artifacts through the same pipeline so they join on `circuit`).

## Circuits

The 35 circuits are a frozen Clifford+T (and CNOT+T) decomposition of circuits
from FTCircuitBench and MQT Bench (origin and licenses in `NOTICE.md`), so
the suite is self-contained — no external dataset needed:

- `circuits/`     — Clifford+T QASM (what rushhour and the H-aware baselines compile).
- `circuits_cxt/` — CNOT+T QASM (fed to the CX+T routers DASCOT / SCMR).

`paper.toml`'s `circuit_root` points at `benchmarks/suite/circuits`; override it with
`$CIRCUIT_ROOT=benchmarks/suite/circuits_cxt` for the routers. The compiler accepts the
Clifford+T basis directly and does no further optimization, so it sees the same
gate stream as the baselines.

## Workflow

```bash
# rushhour: native compile + score across the d sweep
cargo run --release --example rushhour_sweep -- benchmarks/suite/paper.toml out/rushhour.csv

# CX+T routers: build per-seed artifacts from the CNOT+T set, then score them
# through the same pipeline (produces a CSV column-identical to rushhour's)
CIRCUIT_ROOT=benchmarks/suite/circuits_cxt \
  python benchmarks/run/run_dascot_artifacts.py benchmarks/suite/paper.toml out/dascot/
cargo run --release --example eval_artifacts -- benchmarks/suite/paper.toml out/dascot.csv out/dascot/
```

## Schema

`paper.toml` carries `circuit_root`, `d_min`, `d_max`, a `[noise]` block,
`[[chip]]` entries (`name / width / height`, physical qubits — present for
chip-constrained pricing; the rectangle sweep and artifact scorer are
chip-independent), and one `[[circuit]]` entry per circuit with `name / path`.
`path` is a bare filename resolved against `circuit_root` (or `$CIRCUIT_ROOT`);
`name` is the stable identifier that joins rushhour's rows to the baselines'
scored artifacts.
