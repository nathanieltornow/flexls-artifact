Vendored from https://github.com/latticesurgery-com/liblsqecc. The compiled
sources (`src/`, `include/`, `CMakeLists.txt`) are byte-identical to upstream
commit 3b80804; files that do not affect the binary (CI workflows, `.gitignore`,
`npm/`, some regression fixtures) differ, so the copy came from a distribution
rather than a clone.

The evaluation runs this tree's `lsqecc_slicer`, built with
`cmake -DCMAKE_BUILD_TYPE=Release` (see `benchmarks/run/run_liblsqecc.py`), in
the `compact_no_clogging` layout at `--disttime 2`, and prices exposure on the
active volume the slicer reports.

Checked against upstream HEAD `fddaecf` (2026-07-31): on ten suite circuits the
two binaries agree on every reported metric, and the materialized per-slice JSON
is byte-identical, so the intervening commits (20cef98, 184375e, 6f7e632,
fddaecf) change performance and features only. Upstream has since replaced the
`-q` flag with `-I qasm`, which the runner would need before building on HEAD.
