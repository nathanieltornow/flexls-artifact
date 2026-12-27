#!/usr/bin/env bash
# Run the artifact baselines for a manifest and score them across code distance.
#
#   benchmarks/run/run_baselines.sh <manifest.toml> <out_dir>
#
# Compiles every circuit in <manifest.toml> with DASCOT and SCMR, then scores each
# artifact across the manifest's d-range (the `eval_artifacts` example, whose CSV
# shares the `rushhour_sweep` schema). Circuit paths, the code-distance range, and
# the noise model all come from the manifest; export CIRCUIT_ROOT to override the
# manifest's `circuit_root` (both baselines read the CNOT+T `cxt` basis).
#
# Layout written under <out_dir>/:
#   dascot/       DASCOT trial artifacts   <name>.s<seed>.json
#   scmr/         SCMR artifacts           <name>.json
#   dascot.csv    d-sweep score of dascot/
#   scmr.csv      d-sweep score of scmr/
#
# SCMR needs the run-scmr binary (clone external/qmr-compiler-generator and
# `cargo build --release --bin run-scmr`, or point RUN_SCMR_BIN at it); if it is
# absent SCMR is skipped with a warning and DASCOT still runs. Scoring needs the
# prebuilt example binary (`cargo build --release --example eval_artifacts`).
set -euo pipefail

usage() { echo "usage: $(basename "$0") <manifest.toml> <out_dir>" >&2; exit 1; }
[ $# -eq 2 ] || usage

MANIFEST=$(realpath "$1")
mkdir -p "$2"; OUT=$(realpath "$2")
cd "$(dirname "$0")/../.."          # repo root — manifest circuit_root is relative to it

SCORER=target/release/examples/eval_artifacts
if [ ! -x "$SCORER" ]; then
    echo "error: $SCORER not built — run:" >&2
    echo "  nix develop --command cargo build --release --example eval_artifacts" >&2
    exit 1
fi

# --- DASCOT (bundled pure-python solver; always available under the bench env) ---
echo "== DASCOT =="
uv run --group bench python -m benchmarks.run.run_dascot \
    --suite "$MANIFEST" --out "$OUT/dascot"
"$SCORER" "$MANIFEST" "$OUT/dascot.csv" "$OUT/dascot"

# --- SCMR (needs the external run-scmr compiler) ---
: "${RUN_SCMR_BIN:=$PWD/external/qmr-compiler-generator/target/release/run-scmr}"
if [ -x "$RUN_SCMR_BIN" ]; then
    export RUN_SCMR_BIN
    echo "== SCMR =="
    # `--onepass`: a single simulated-annealing mapping search + A* routing — fast
    # and reliable. SCMR's `--parallel` runs one SA restart per core (rayon), which
    # can run for a long time (paper timeout: 1 h) and rarely wins quickly, so it is
    # a poor default here. (The `--mode=` form is required: the values start `-`.)
    uv run --group bench python -m benchmarks.run.run_scmr \
        --suite "$MANIFEST" --out "$OUT/scmr" --architecture square_sparse --mode=--onepass
    "$SCORER" "$MANIFEST" "$OUT/scmr.csv" "$OUT/scmr"
else
    echo "== SCMR skipped: run-scmr not found at $RUN_SCMR_BIN ==" >&2
    echo "   clone external/qmr-compiler-generator and 'cargo build --release --bin run-scmr', or set RUN_SCMR_BIN" >&2
fi

echo "done -> $OUT"
