"""Smoke tests for circuit loading and Clifford+T lowering."""

from __future__ import annotations

import math

import pytest

from puremagic.circuits import (
    BENCHMARK_NAMES,
    load_qiskit_circuit,
    lower_to_clifford_t,
)
from puremagic.transpile import CLIFFORD_GATES, transpile


def test_all_benchmarks_loadable(benchmark_dataset):
    assert len(BENCHMARK_NAMES) == 29
    for name in ["DNN_8", "Hubbard_18", "QAOA_16", "QFT_16", "QV_8", "Heisenberg_9"]:
        qc = load_qiskit_circuit(name)
        assert qc.num_qubits > 0


def test_hubbard_has_18_qubits():
    qc = load_qiskit_circuit("Hubbard_18")
    assert qc.num_qubits == 18


def test_lowering_emits_only_clifford_t(benchmark_dataset):
    qc = load_qiskit_circuit("Heisenberg_9")
    gates = lower_to_clifford_t(qc, recursion_degree=1)
    allowed = CLIFFORD_GATES | {"t", "tdg"}
    assert gates
    for name, qubits in gates:
        assert name in allowed
        assert all(0 <= q < qc.num_qubits for q in qubits)


def test_product_count_independent_of_weight_limit(benchmark_dataset):
    qc = load_qiskit_circuit("Heisenberg_9")
    gates = lower_to_clifford_t(qc, recursion_degree=1)
    n_t = sum(1 for n, _ in gates if n in ("t", "tdg"))
    for omega in (1, 2, math.inf):
        res = transpile(gates, qc.num_qubits, omega=omega)
        assert res.n_t_gates == n_t
