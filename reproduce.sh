#!/usr/bin/env bash
# Reproduce the paper's results from this checkout, with a pass/fail per step.
#
#   ./reproduce.sh quick        build, test, figures and tables from the
#                               committed data, checked against the reference
#                               copies                             (~3 min)
#   ./reproduce.sh smoke        quick, then every data producer on one circuit,
#                               checked row by row against the shipped data
#                                                                  (~5 min)
#   ./reproduce.sh claims [DIR] recompile 13 circuits with RushHour, check every
#                               result against the recorded data, and explain
#                               what it says about the paper's main claims
#                                                       (~25 min on 4 cores)
#   ./reproduce.sh full [DIR]   quick, then every CSV regenerated on the paper
#                               suite into DIR, checked against the shipped
#                               data, and the figures rebuilt from it
#                                                     (CPU-days; see ARTIFACT.md)
#   ./reproduce.sh check DIR    the checks of `full` on a DIR regenerated earlier
#
# Runs inside the pinned toolchain (`nix develop`) if not already in it.
set -uo pipefail
cd "$(dirname "$0")"
if ! command -v cargo >/dev/null 2>&1; then
    exec nix develop --command "$0" "$@"
fi

mode=${1:-quick}
dir=${2:-}
log=$(mktemp -t reproduce.XXXXXX.log)
scratch=$(mktemp -d -t reproduce.XXXXXX)
trap 'rm -rf "$scratch"' EXIT
bench="uv run --frozen --group bench python"
failures=0

step() {
    local name=$1; shift
    local t0=$SECONDS
    if "$@" >>"$log" 2>&1; then
        printf '  PASS  %-52s %4ds\n' "$name" $((SECONDS - t0))
    else
        printf '  FAIL  %-52s %4ds   (see %s)\n' "$name" $((SECONDS - t0)) "$log"
        failures=$((failures + 1))
        return 1
    fi
}

# The numbers macros and tables regenerated from a data directory, compared
# with the reference copies. Tables must match byte for byte unless
# `tables=no`; a macro may move only if benchmarks/reference/
# variable-macros.txt lists it under one of the allowed classes.
check_outputs() {
    local data=$1 out=$2 classes=$3 tables=${4:-yes}
    mkdir -p "$out"
    make --no-print-directory figures FIG_DIR="$out" DATA_DIR="$data" >>"$log" 2>&1 || return 1
    local ok=0
    for ref in benchmarks/reference/*.tex; do
        local name; name=$(basename "$ref")
        if [ "$name" = numbers.tex ]; then
            local moved allowed unexpected
            moved=$(diff <(grep '^\\newcommand' "$ref") <(grep '^\\newcommand' "$out/$name") \
                    | grep '^>' | sed -E 's/.*\\newcommand\{\\([A-Za-z]+)\}.*/\1/' | sort -u)
            allowed=$(grep -vE '^#|^$' benchmarks/reference/variable-macros.txt \
                      | awk -v c="$classes" 'index(" " c " ", " " $2 " ") {print $1}' | sort -u)
            unexpected=$(comm -23 <(echo "$moved") <(echo "$allowed") | grep -v '^$' || true)
            [ -n "$moved" ] && echo "        moved: $(echo $moved)" | tee -a "$log"
            if [ -n "$unexpected" ]; then echo "  differs: numbers.tex, unexpected: $(echo $unexpected)" | tee -a "$log"; ok=1; fi
        elif [ "$tables" = yes ] && ! cmp -s "$ref" "$out/$name"; then
            echo "  differs: $name" | tee -a "$log"; ok=1
        fi
    done
    return $ok
}

# A copy of a regenerated data directory with DASCOT's file replaced by the
# shipped one, so the deterministic part of the pipeline is checked alone.
without_dascot() {
    local data=$1 out=$2
    mkdir -p "$out"
    for f in "$data"/*.csv; do ln -sf "$(realpath "$f")" "$out/"; done
    ln -sf "$(realpath benchmarks/data/dascot.csv)" "$out/dascot.csv"
}

check_data() {
    local data=$1
    $bench -m benchmarks.run.compare_data "$data" | tee -a "$log" | tail -n +2 | sed 's/^/        /'
    [ "${PIPESTATUS[0]}" -eq 0 ]
}

echo "reproduce: $mode   (log: $log)"
case $mode in
    quick|smoke|full)
        step "cargo build --release"                  cargo build --release
        step "cargo test --release"                   cargo test --release
        step "make baselines"                         make baselines
        step "make test-baselines"                    make test-baselines
        step "figures + tables match reference"       check_outputs benchmarks/data "$scratch/fig" "wall-clock"
        ;;
esac
case $mode in
    claims)
        dir=${dir:-$PWD/reproduced/claims}
        mkdir -p "$dir"
        dir=$(realpath "$dir")
        echo "Compiling 13 circuits, about 14,000 operating points. This takes about"
        echo "25 minutes on 4 cores, and less on more cores. To see the progress, run"
        echo "tail -f $log in a second shell."
        step "make bench-env"  make bench-env
        step "compile the 13 circuits" \
            cargo run --release --example rushhour_sweep -- \
                benchmarks/suite/claims.toml "$dir/rushhour.csv"
        if [ $failures -eq 0 ]; then
            (cd benchmarks/plot && PYTHONPATH=. $bench ../claims/check_claims.py "$dir/rushhour.csv") \
                | tee "$dir/report.txt"
            [ "${PIPESTATUS[0]}" -eq 0 ] || failures=$((failures + 1))
            echo "The report is saved in $dir/report.txt"
        fi
        ;;
    quick) ;;
    smoke)
        step "make data on benchmarks/suite/smoke.toml" \
            make data SUITE=benchmarks/suite/smoke.toml DATA_DIR="$scratch/data" \
                 SWEEPS="$scratch/sweeps" TIMEOUT=120
        step "regenerated rows match the shipped data"  check_data "$scratch/data"
        ;;
    full)
        dir=${dir:-$PWD/reproduced}
        mkdir -p "$dir"
        dir=$(realpath "$dir")
        step "make data on benchmarks/suite/paper.toml -> $dir" \
            make data DATA_DIR="$dir/data" SWEEPS="$dir/sweeps"
        ;&
    check)
        [ -n "$dir" ] || { echo "usage: $0 check DIR"; exit 2; }
        dir=$(realpath "$dir")
        step "regenerated rows match the shipped data"   check_data "$dir/data"
        without_dascot "$dir/data" "$scratch/det"
        step "tables + numbers from regenerated data (DASCOT as shipped)" \
            check_outputs "$scratch/det" "$dir/figures-det" "wall-clock"
        step "numbers with DASCOT re-routed move only in its macros" \
            check_outputs "$dir/data" "$dir/figures" "wall-clock dascot" no
        ;;
    *) echo "usage: $0 {quick|smoke|claims [DIR]|full [DIR]|check DIR}"; exit 2 ;;
esac

if [ $failures -eq 0 ]; then
    echo "reproduce: all steps passed"
else
    echo "reproduce: $failures step(s) failed; details in $log"
    exit 1
fi
