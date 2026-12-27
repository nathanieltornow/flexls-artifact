#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CLI_BIN="${CLI_BIN:-${ROOT_DIR}/build/nwqec-cli}"
BENCH_DIR="${BENCH_DIR:-${ROOT_DIR}/benchmarks}"
DATA_DIR="${DATA_DIR:-${ROOT_DIR}/data}"
PBC_DIR="${DATA_DIR}/pbc"
CR_DIR="${DATA_DIR}/cr"
LOG_DIR="${DATA_DIR}/logs"
DONE_STAMP="${DATA_DIR}/.collection_done"

FORCE=0
if [[ "${1:-}" == "--force" ]]; then FORCE=1; fi
mkdir -p "${PBC_DIR}" "${CR_DIR}" "${LOG_DIR}"

if [[ ! -x "${CLI_BIN}" ]]; then
  echo "Error: nwqec-cli not found at: ${CLI_BIN}" >&2
  exit 1
fi

if [[ "${FORCE}" -eq 0 && -f "${DONE_STAMP}" ]]; then
  echo "Collection already done (${DONE_STAMP}). Use --force to re-run."
  exit 0
fi

find "${PBC_DIR}" -type f ! -name "qft_n18_pbc.qasm" -delete
find "${LOG_DIR}" -type f -name "*_pbc.log" ! -name "qft_n18_pbc.log" -delete

find "${BENCH_DIR}" -maxdepth 1 -type f -name "*.qasm" | sort | while IFS= read -r qasm_path; do
  qasm_file="$(basename "${qasm_path}")"
  stem="${qasm_file%.qasm}"
  cr_out="${CR_DIR}/${stem}_cr.qasm"
  cr_log="${LOG_DIR}/${stem}_cr.log"

  if [[ "${stem}" == "qft_n18" ]]; then
    pbc_out="${PBC_DIR}/${stem}_pbc.qasm"
    pbc_log="${LOG_DIR}/${stem}_pbc.log"
    "${CLI_BIN}" "${qasm_path}" --pbc -o "${pbc_out}" >"${pbc_log}" 2>&1
  fi

  "${CLI_BIN}" "${qasm_path}" --cr --keep-ccx -o "${cr_out}" >"${cr_log}" 2>&1
done

date > "${DONE_STAMP}"
echo "Done: data in ${DATA_DIR}"
