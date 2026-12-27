"""Real benchmark circuits from QASMBench and MQT Bench.

The paper sources its circuits from FTCircuitBench (which curates QASMBench) and
MQT Bench.  This loader fetches the actual QASMBench OpenQASM files -- the same
algorithm instances at the same qubit counts -- caches them locally, and lowers
them to Clifford+T with the GridSynth front-end (matching the paper's synthesis
step).  MQT Bench circuits are generated on demand for families QASMBench does
not cover.

Requires network access on first use to download the QASMBench files; cached
copies are reused afterwards.  Requires ``qiskit`` and ``pygridsynth`` (and
``mqt.bench`` only for the MQT-sourced families).
"""

from __future__ import annotations

import os
import urllib.request
from functools import lru_cache

from ..circuit import Circuit
from ..frontend import qiskit_to_circuit

_QASMBENCH_RAW = "https://raw.githubusercontent.com/pnnl/QASMBench/master"
_CACHE_DIR = os.environ.get(
    "O3LS_BENCH_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "o3ls_qasmbench")
)

# paper benchmark name -> (QASMBench category, directory/file stem)
_QASMBENCH = {
    "adder_n4": ("small", "adder_n4"),
    "adder_n28": ("large", "adder_n28"),
    "adder_n64": ("large", "adder_n64"),
    "adder_n118": ("large", "adder_n118"),
    "bell_n4": ("small", "bell_n4"),
    "cat_n4": ("small", "cat_state_n4"),
    "cat_n22": ("medium", "cat_state_n22"),
    "qft_n4": ("small", "qft_n4"),
    "qft_n18": ("medium", "qft_n18"),
    "ising_n10": ("small", "ising_n10"),
    "ising_n26": ("medium", "ising_n26"),
    "ising_n34": ("large", "ising_n34"),
    "knn_n25": ("medium", "knn_n25"),
    "knn_n31": ("large", "knn_n31"),
    "multiplier_n15": ("medium", "multiplier_n15"),
    "multiplier_n45": ("large", "multiplier_n45"),
    "swap_test_n25": ("medium", "swap_test_n25"),
    "wstate_n3": ("small", "wstate_n3"),
    "wstate_n27": ("medium", "wstate_n27"),
    "dnn_n8": ("small", "dnn_n8"),
    "dnn_n16": ("medium", "dnn_n16"),
    "dnn_n33": ("large", "dnn_n33"),
    "sqrt_n18": ("medium", "square_root_n18"),
    "seca_n11": ("medium", "seca_n11"),
    "hs_n4": ("small", "hs4_n4"),
    "qrng_n4": ("small", "qrng_n4"),
    "vqe_n4": ("small", "vqe_n4"),
    "vqe_n24": ("medium", "vqe_n24"),
    "bv_n14": ("medium", "bv_n14"),
    "ghz_n23": ("medium", "ghz_state_n23"),
}

# paper benchmark name -> (MQT benchmark name, circuit size)
_MQT = {
    "qftentangled_n5": ("qftentangled", 5),
    "qnn_n6": ("qnn", 6),
    "qpe_n5": ("qpeexact", 5),
    "grover_n4": ("grover", 4),
}


def _download(category: str, stem: str) -> str:
    """Fetch a QASMBench file, caching it.  The write is atomic (download to a
    per-process temp file then ``os.replace``) so concurrent workers never
    observe a partially-written file."""
    os.makedirs(_CACHE_DIR, exist_ok=True)
    local = os.path.join(_CACHE_DIR, f"{stem}.qasm")
    if not os.path.exists(local):
        url = f"{_QASMBENCH_RAW}/{category}/{stem}/{stem}.qasm"
        tmp = f"{local}.{os.getpid()}.tmp"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, local)  # atomic on the same filesystem
    return local


def prefetch(names) -> None:
    """Download every benchmark's file serially before any parallel use, so the
    workers all read complete cached files."""
    for name in names:
        if name in _QASMBENCH:
            _download(*_QASMBENCH[name])


@lru_cache(maxsize=256)
def get_real(name: str, epsilon: float = 1e-5) -> Circuit:
    """Load a real benchmark circuit and lower it to Clifford+T.

    ``name`` is a paper benchmark name (e.g. ``"ising_n26"``).  QASMBench files
    are downloaded and cached on first use; MQT families are generated.
    """
    if name in _QASMBENCH:
        from qiskit.qasm2 import LEGACY_CUSTOM_INSTRUCTIONS, load

        category, stem = _QASMBENCH[name]
        path = _download(category, stem)
        qc = load(path, custom_instructions=LEGACY_CUSTOM_INSTRUCTIONS)
        circuit = qiskit_to_circuit(qc, epsilon=epsilon, name=name)
        expected = int(name.rsplit("_n", 1)[1]) if "_n" in name else None
        if circuit.n == 0 or (expected is not None and circuit.n < expected):
            raise ValueError(
                f"{name}: loaded {circuit.n} qubits (expected >= {expected}); "
                "cached file may be corrupt -- delete the cache and retry"
            )
        return circuit

    if name in _MQT:
        from mqt.bench import BenchmarkLevel, get_benchmark

        mqt_name, size = _MQT[name]
        qc = get_benchmark(mqt_name, BenchmarkLevel.ALG, circuit_size=size)
        return qiskit_to_circuit(qc, epsilon=epsilon, name=name)

    raise KeyError(f"unknown real benchmark {name!r}; available: {sorted(available())}")


def available():
    return tuple(sorted(set(_QASMBENCH) | set(_MQT)))


# The paper's headline benchmark suite, restricted to instances that compile in
# reasonable time on a laptop (the very large adders/multipliers are available
# by name but omitted from the default sweep).
DEFAULT_SUITE = (
    "adder_n4",
    "bell_n4",
    "cat_n22",
    "qft_n4",
    "ising_n26",
    "ising_n34",
    "knn_n25",
    "multiplier_n15",
    "swap_test_n25",
    "wstate_n27",
    "seca_n11",
    "hs_n4",
    "dnn_n8",
    "sqrt_n18",
)
