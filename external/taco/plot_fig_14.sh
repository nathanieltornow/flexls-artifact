#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
read -r -a PYTHON_CMD <<< "${PYTHON_BIN}"

[[ "${1:-}" == "--force-collect" ]] && bash "${ROOT_DIR}/scripts/collect_data_fig_5_14_17.sh" --force || true
[[ -f "${ROOT_DIR}/data/pbc/qft_n18_pbc.qasm" && -f "${ROOT_DIR}/data/cr/qft_n18_cr.qasm" ]] || bash "${ROOT_DIR}/scripts/collect_data_fig_5_14_17.sh"

"${PYTHON_CMD[@]}" "${ROOT_DIR}/scripts/compute_fig5_fig14_qft_metrics.py" \
  --original "${ROOT_DIR}/benchmarks/qft_n18.qasm" \
  --pbc "${ROOT_DIR}/data/pbc/qft_n18_pbc.qasm" \
  --taco "${ROOT_DIR}/data/cr/qft_n18_cr.qasm" \
  --out-opweights "${ROOT_DIR}/results/fig5_qft_op_weight_distribution.csv" \
  --out-parallelism "${ROOT_DIR}/results/fig14_qft_gate_parallelism_layers.csv"

"${PYTHON_CMD[@]}" "${ROOT_DIR}/scripts/plot_fig14_gate_parallelism.py" \
  --input "${ROOT_DIR}/results/fig14_qft_gate_parallelism_layers.csv" \
  --output "${ROOT_DIR}/figures/fig14_qft_gate_parallelism.pdf"
