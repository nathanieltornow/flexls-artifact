# Vendored baselines

Committed source copies of the lattice-surgery compilers the comparison runs
against — vendored (not git submodules) so the results reproduce from this repo
alone, each pinned at the exact state used for the numbers. Regenerable local
build state (Python `.venv/`, C++ `build/`, `__pycache__/`) is gitignored, so
build each in place before invoking its driver in `benchmarks/run/`.

| dir | compiler | reference |
|---|---|---|
| `taco/`      | TACO — transpiler-architecture co-design | [arXiv:2412.15434](https://arxiv.org/abs/2412.15434) |
| `dascot/`    | DASCOT — simulated-annealing mapper + router for CX+T circuits | [arXiv:2311.18042](https://arxiv.org/abs/2311.18042) |
| `lsqca/`     | LSQCA — code-beat-accurate floorplan simulator (load/store) | [arXiv:2412.20486](https://arxiv.org/abs/2412.20486) |
| `o3ls/`      | O3LS — optimizing lattice-surgery compiler | [arXiv:2604.15099](https://arxiv.org/abs/2604.15099) |
| `puremagic/` | PureMagic — from-paper reimplementation (validation history; superseded) | [arXiv:2512.06484](https://arxiv.org/abs/2512.06484) |
| `puremagic-artifact/` | PureMagic — released artifact, the version the comparison replays. Not included, because it has no license; `benchmarks/puremagic-replay/fetch_puremagic.sh` downloads it | [arXiv:2512.06484](https://arxiv.org/abs/2512.06484) |
| `liblsqecc/` | liblsqecc (LSC) — static compact-layout slicer (C++) | [arXiv:2302.02459](https://arxiv.org/abs/2302.02459) |
| `topols/`    | TopoLS — per-layer MCTS ZX-block compiler | [arXiv:2601.23109](https://arxiv.org/abs/2601.23109) |

The bundled license and provenance files describe the corresponding upstream
sources and their terms.
The matching `benchmarks/run/run_*.py` shows how the comparison drives it.
