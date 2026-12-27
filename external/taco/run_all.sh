#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

rm -rf "${ROOT_DIR}/build" "${ROOT_DIR}/data" "${ROOT_DIR}/results" "${ROOT_DIR}/figures"

cmake -S "${ROOT_DIR}" -B "${ROOT_DIR}/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "${ROOT_DIR}/build" -j

PYTHON_BIN="${PYTHON_BIN}" "${ROOT_DIR}/plot_fig_5.sh"
PYTHON_BIN="${PYTHON_BIN}" "${ROOT_DIR}/plot_fig_14.sh"
PYTHON_BIN="${PYTHON_BIN}" "${ROOT_DIR}/plot_fig_17.sh"
PYTHON_BIN="${PYTHON_BIN}" "${ROOT_DIR}/plot_fig_20.sh" 
PYTHON_BIN="${PYTHON_BIN}" "${ROOT_DIR}/plot_fig_21.sh"
PYTHON_BIN="${PYTHON_BIN}" "${ROOT_DIR}/plot_fig_22.sh"

echo "Done. Generated figures are in ${ROOT_DIR}/figures and CSVs are in ${ROOT_DIR}/results."
