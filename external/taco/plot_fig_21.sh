#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLI_BIN="${CLI_BIN:-${ROOT_DIR}/build/nwqec-cli}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
read -r -a PYTHON_CMD <<< "${PYTHON_BIN}"

[[ "${1:-}" == "--force-collect" ]] && "${PYTHON_CMD[@]}" "${ROOT_DIR}/scripts/compute_fig21_fig22_compare_prior.py" \
  --cli "${CLI_BIN}" \
  --synthetiq-dir "${ROOT_DIR}/synthetiq" \
  --trasyn-dir "${ROOT_DIR}/trasyn" \
  --synthetiq-csv "${ROOT_DIR}/results/fig21_synthetiq_compare.csv" \
  --trasyn-csv "${ROOT_DIR}/results/fig22_trasyn_compare.csv" || true

[[ -f "${ROOT_DIR}/results/fig21_synthetiq_compare.csv" ]] || "${PYTHON_CMD[@]}" "${ROOT_DIR}/scripts/compute_fig21_fig22_compare_prior.py" \
  --cli "${CLI_BIN}" \
  --synthetiq-dir "${ROOT_DIR}/synthetiq" \
  --trasyn-dir "${ROOT_DIR}/trasyn" \
  --synthetiq-csv "${ROOT_DIR}/results/fig21_synthetiq_compare.csv" \
  --trasyn-csv "${ROOT_DIR}/results/fig22_trasyn_compare.csv"

"${PYTHON_CMD[@]}" "${ROOT_DIR}/scripts/plot_fig21_fig22_compare_prior.py" \
  --synthetiq-csv "${ROOT_DIR}/results/fig21_synthetiq_compare.csv" \
  --trasyn-csv "${ROOT_DIR}/results/fig22_trasyn_compare.csv" \
  --fig21 "${ROOT_DIR}/figures/fig21_synthetiq_clifford_summary.pdf" \
  --fig22 "${ROOT_DIR}/figures/fig22_trasyn_clifford_summary.pdf"
