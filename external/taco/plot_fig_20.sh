#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLI_BIN="${CLI_BIN:-${ROOT_DIR}/build/nwqec-cli}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
read -r -a PYTHON_CMD <<< "${PYTHON_BIN}"

FORCE=0
if [[ "${1:-}" == "--force-collect" ]]; then
  FORCE=1
fi

mkdir -p "${ROOT_DIR}/data/fig20_qft_baseline" "${ROOT_DIR}/data/fig20_qft_logs" "${ROOT_DIR}/results" "${ROOT_DIR}/figures"
ARGS=(
  --cli "${CLI_BIN}"
  --baseline-dir "${ROOT_DIR}/data/fig20_qft_baseline"
  --logs-dir "${ROOT_DIR}/data/fig20_qft_logs"
  --output "${ROOT_DIR}/results/fig20_large_benchmarks_reduction_ratios.csv"
)
if [[ "${FORCE}" -eq 1 ]]; then
  ARGS+=(--force)
fi

"${PYTHON_CMD[@]}" "${ROOT_DIR}/scripts/compute_fig20_large_qft_reduction_data.py" "${ARGS[@]}"
"${PYTHON_CMD[@]}" "${ROOT_DIR}/scripts/plot_fig20_large_benchmarks.py" \
  --input "${ROOT_DIR}/results/fig20_large_benchmarks_reduction_ratios.csv" \
  --output "${ROOT_DIR}/figures/fig20_large_benchmarks.pdf"
