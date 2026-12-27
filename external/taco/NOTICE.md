# TACO artifact (NWQEC)

Artifact-evaluation bundle for TACO (Wang et al., arXiv:2412.15434),
containing the NWQEC transpiler (C++ sources, `include/` + `tools/`), its
figure-reproduction scripts, and the paper's benchmark circuits. Upstream
codebase: https://github.com/pnnl/nwqec (MIT license). `LICENSE` contains the
upstream terms from https://github.com/pnnl/nwqec/blob/main/LICENSE.
The `trasyn/` and
`synthetiq/` synthesis-comparison bundles from the original artifact are
omitted; they are not used here.

The TACO baseline runner (`benchmarks/run/run_taco.py`) uses the `nwqec`
PyPI package, whose Clifford-reduction output is byte-identical in gate
histogram to this artifact's reference build on the benchmark suite. The
artifact serves as the provenance pin and as the calibration source: its
generated 20-qubit QFT reproduces the paper's Table-II constrained cycle
count within 4% under the runner's schedule model.

Build (not required for the baseline): `cmake -S . -B build
-DCMAKE_BUILD_TYPE=Release && cmake --build build -j`.
