#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
read -r -a PYTHON_CMD <<< "${PYTHON_BIN}"

[[ "${1:-}" == "--force-collect" ]] && bash "${ROOT_DIR}/scripts/collect_data_fig_5_14_17.sh" --force || true
[[ -d "${ROOT_DIR}/data/logs" && "$(find "${ROOT_DIR}/data/logs" -maxdepth 1 -name '*_cr.log' | wc -l | tr -d ' ')" -gt 0 ]] || bash "${ROOT_DIR}/scripts/collect_data_fig_5_14_17.sh"

bash "${ROOT_DIR}/scripts/compute_fig17_reduction_ratio_data.sh" \
  "${ROOT_DIR}/data/logs" \
  "${ROOT_DIR}/results/fig17_clifford_reduction_ratios.csv"

"${PYTHON_CMD[@]}" "${ROOT_DIR}/scripts/plot_fig17_reduction_ratio.py" \
  --input "${ROOT_DIR}/results/fig17_clifford_reduction_ratios.csv" \
  --output "${ROOT_DIR}/figures/fig17_clifford_reductions.pdf"
