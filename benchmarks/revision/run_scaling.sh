#!/usr/bin/env bash
# Compile scaled Ising circuits at three headroom levels and record compile
# time and makespan over the dependency floor. Usage: run_scaling.sh <outdir>
set -u
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SRC=$ROOT/benchmarks/suite/circuits/ftcb_ising_1d_5t_n100_s0.qasm
GEN=$ROOT/benchmarks/revision/gen_ising_scaled.py
FLOOR=$ROOT/benchmarks/revision/dep_floor.py
BIN=$ROOT/target/release/examples/compile
[ -x "$BIN" ] || { echo "missing $BIN; run: cargo build --release --example compile" >&2; exit 1; }
mkdir -p "$OUT"
echo "qubits,steps,t_gates,floor,tpq_label,region,makespan,over_floor,reshapes,compile_s" > "$OUT/scaling.csv"
for spec in "100 5" "200 5" "400 5" "1000 5" "400 30" "1000 12"; do
  set -- $spec; N=$1; S=$2
  C=$OUT/ising_n${N}_s${S}.qasm
  python3 "$GEN" "$SRC" "$N" "$S" "$C"
  T=$(grep -c -E '^(t|tdg) ' "$C")
  F=$(python3 "$FLOOR" "$C")
  python3 - "$N" > "$OUT/regions_$N.txt" <<'PY'
import math, sys
n = int(sys.argv[1])
def sq(f):
    a = math.ceil(math.sqrt(f * n)); b = math.ceil(f * n / a); return f"{a}x{b}"
print("tight", sq(1.3)); print("medium", sq(3.0)); print("roomy", f"8x{math.ceil(6.4 * n / 8)}")
PY
  while read LABEL REG; do
    LINE=$("$BIN" "$C" --region "$REG" 2>&1 | tail -1)
    MS=$(echo "$LINE" | sed -n 's/.*makespan \([0-9.]*\) rounds.*/\1/p')
    RS=$(echo "$LINE" | sed -n 's/.*(\([0-9]*\) reshapes.*/\1/p')
    CS=$(echo "$LINE" | sed -n 's/.*compiled in \([0-9.]*\)s.*/\1/p')
    OF=$(python3 -c "print(round($MS/$F,3) if '$MS' else '')" 2>/dev/null)
    echo "$N,$S,$T,$F,$LABEL,$REG,$MS,$OF,$RS,$CS" >> "$OUT/scaling.csv"
    echo "$N,$S,$T,$F,$LABEL,$REG,$MS,$OF,$RS,$CS | $LINE"
  done < "$OUT/regions_$N.txt"
done
