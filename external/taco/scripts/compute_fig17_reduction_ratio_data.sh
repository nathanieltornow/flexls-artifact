#!/usr/bin/env bash
set -euo pipefail

# Parse CR logs and compute Clifford reduction ratio per benchmark.
#
# Baseline Clifford count = first "Gate Count Breakdown" in each *_cr.log:
#   h + s + sdg + cx + 8*ccx
#
# Post-TACO Clifford count = last "Gate Count Breakdown" in each *_cr.log:
#   use s_pauli when present (current --cr behavior);
#   otherwise fallback to h + s + sdg + cx + sx + sxdg.
#
# Output: CSV file with per-benchmark counts and reduction ratios.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${1:-${ROOT_DIR}/data/logs}"
OUT_CSV="${2:-${ROOT_DIR}/results/fig17_clifford_reduction_ratios.csv}"

if [[ ! -d "${LOG_DIR}" ]]; then
  echo "Error: log directory not found: ${LOG_DIR}" >&2
  exit 1
fi

has_logs=0
for _ in "${LOG_DIR}"/*_cr.log; do
  if [[ -f "$_" ]]; then
    has_logs=1
    break
  fi
done

if [[ "${has_logs}" -eq 0 ]]; then
  echo "Error: no *_cr.log files found in ${LOG_DIR}" >&2
  exit 1
fi

mkdir -p "$(dirname "${OUT_CSV}")"

benchmark_label() {
  case "$1" in
    qft_n18) echo "qft" ;;
    qpe_n9) echo "qpe" ;;
    ising_n26) echo "ising" ;;
    wstate_n76) echo "w_state" ;;
    adder_8) echo "adder" ;;
    csla_mux_3) echo "csla_mux" ;;
    hwb10) echo "hwb" ;;
    qcla_mod_7) echo "qcla_mod" ;;
    *) echo "$1" ;;
  esac
}

baseline_clifford_count() {
  local log_file="$1"
  awk '
    function trim(s) { sub(/^[[:space:]]+/, "", s); sub(/[[:space:]]+$/, "", s); return s }
    /Gate Count Breakdown:/ { section++; in_block = (section == 1); next }
    in_block && /Derived Statistics:/ { in_block = 0; next }
    in_block {
      line = $0
      line = trim(line)
      if (line ~ /:/) {
        split(line, parts, ":")
        gate = trim(parts[1])
        count_str = trim(parts[2])
        sub(/[[:space:]].*$/, "", count_str)
        if (count_str !~ /^[0-9]+$/) {
          next
        }
        count = count_str + 0
        if (gate == "h" || gate == "s" || gate == "sdg" || gate == "cx") {
          sum += count
        } else if (gate == "ccx") {
          sum += (8 * count)
        }
      }
    }
    END { printf "%.0f\n", sum + 0 }
  ' "${log_file}"
}

post_cr_clifford_count() {
  local log_file="$1"
  local total_sections
  total_sections="$(grep -c 'Gate Count Breakdown:' "${log_file}")"
  if [[ "${total_sections}" -eq 0 ]]; then
    echo "0"
    return
  fi

  awk -v target="${total_sections}" '
    function trim(s) { sub(/^[[:space:]]+/, "", s); sub(/[[:space:]]+$/, "", s); return s }
    /Gate Count Breakdown:/ { section++; in_block = (section == target); next }
    in_block && /Derived Statistics:/ { in_block = 0; next }
    in_block {
      line = $0
      line = trim(line)
      if (line ~ /:/) {
        split(line, parts, ":")
        gate = trim(parts[1])
        count_str = trim(parts[2])
        sub(/[[:space:]].*$/, "", count_str)
        if (count_str !~ /^[0-9]+$/) {
          next
        }
        count = count_str + 0
        if (gate == "s_pauli") {
          spauli_sum += count
        }
        if (gate == "h" || gate == "s" || gate == "sdg" || gate == "cx" || gate == "sx" || gate == "sxdg") {
          fallback_sum += count
        }
      }
    }
    END {
      if (spauli_sum > 0) {
        printf "%.0f\n", spauli_sum + 0
      } else {
        printf "%.0f\n", fallback_sum + 0
      }
    }
  ' "${log_file}"
}

{
  echo "benchmark,stem,log_file,baseline_clifford_count,taco_clifford_count,reduction_ratio,reduction_percent"

  # Keep figure order first; then append any extra logs.
  for stem in qft_n18 qpe_n9 ising_n26 wstate_n76 adder_8 csla_mux_3 hwb10 qcla_mod_7; do
    log_file="${LOG_DIR}/${stem}_cr.log"
    if [[ ! -f "${log_file}" ]]; then
      continue
    fi

    bench="$(benchmark_label "${stem}")"
    baseline="$(baseline_clifford_count "${log_file}")"
    taco="$(post_cr_clifford_count "${log_file}")"

    if [[ "${baseline}" -le 0 ]]; then
      ratio="nan"
      percent="nan"
    else
      ratio="$(awk -v b="${baseline}" -v t="${taco}" 'BEGIN { printf "%.12g", (b - t) / b }')"
      percent="$(awk -v b="${baseline}" -v t="${taco}" 'BEGIN { printf "%.12g", ((b - t) / b) * 100.0 }')"
    fi

    echo "${bench},${stem},$(basename "${log_file}"),${baseline},${taco},${ratio},${percent}"
  done

  # Intentionally do not append extra logs: fig17 uses only benchmark set.
} > "${OUT_CSV}"

echo "Wrote: ${OUT_CSV}"
echo "Preview:"
head -n 20 "${OUT_CSV}"
