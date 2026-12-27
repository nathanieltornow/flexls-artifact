"""Validate Pauli arithmetic and the Pauli-frame transpiler against matrices."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from puremagic.pauli import Pauli
from puremagic.transpile import PauliFrame, transpile, CLIFFORD_GATES

# ---------------------------------------------------------------------------
# Dense matrix helpers for ground-truth comparison.
# ---------------------------------------------------------------------------

_M = {
    "i": np.eye(2, dtype=complex),
    "x": np.array([[0, 1], [1, 0]], dtype=complex),
    "z": np.array([[1, 0], [0, -1]], dtype=complex),
    "h": (1 / math.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex),
    "s": np.array([[1, 0], [0, 1j]], dtype=complex),
}
_M["y"] = 1j * _M["x"] @ _M["z"]
_M["sdg"] = _M["s"].conj().T
_M["sx"] = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)
_M["sxdg"] = _M["sx"].conj().T


def _embed_single(mat: np.ndarray, q: int, n: int) -> np.ndarray:
    out = np.array([[1]], dtype=complex)
    for j in range(n):
        out = np.kron(out, mat if j == q else _M["i"])
    return out


def _embed_two(gate: str, q0: int, q1: int, n: int) -> np.ndarray:
    dim = 2 ** n
    out = np.zeros((dim, dim), dtype=complex)
    for basis in range(dim):
        bits = [(basis >> (n - 1 - k)) & 1 for k in range(n)]
        if gate == "cx":
            if bits[q0] == 1:
                bits[q1] ^= 1
        elif gate == "cz":
            pass
        elif gate == "swap":
            bits[q0], bits[q1] = bits[q1], bits[q0]
        new = 0
        for k in range(n):
            new = (new << 1) | bits[k]
        phase = 1.0
        if gate == "cz":
            o0 = (basis >> (n - 1 - q0)) & 1
            o1 = (basis >> (n - 1 - q1)) & 1
            if o0 == 1 and o1 == 1:
                phase = -1.0
        out[new, basis] = phase
    return out


def _pauli_to_matrix(p: Pauli) -> np.ndarray:
    powers = {0: 1 + 0j, 1: 1j, 2: -1 + 0j, 3: -1j}
    out = np.array([[powers[p.phase]]], dtype=complex)
    for j in range(p.n):
        lab = p.pauli_on(j).lower()
        out = np.kron(out, _M[lab])
    return out


# ---------------------------------------------------------------------------
# Pauli arithmetic.
# ---------------------------------------------------------------------------

def test_pauli_product_phase_matches_matrices():
    rng = random.Random(0)
    for _ in range(200):
        n = rng.randint(1, 3)
        a = Pauli(
            np.array([rng.randint(0, 1) for _ in range(n)], dtype=np.uint8),
            np.array([rng.randint(0, 1) for _ in range(n)], dtype=np.uint8),
            rng.randint(0, 3),
        )
        b = Pauli(
            np.array([rng.randint(0, 1) for _ in range(n)], dtype=np.uint8),
            np.array([rng.randint(0, 1) for _ in range(n)], dtype=np.uint8),
            rng.randint(0, 3),
        )
        prod = a * b
        assert np.allclose(_pauli_to_matrix(prod), _pauli_to_matrix(a) @ _pauli_to_matrix(b))


def test_commutes_with():
    n = 3
    x0 = Pauli.single(n, 0, "X")
    z0 = Pauli.single(n, 0, "Z")
    z1 = Pauli.single(n, 1, "Z")
    assert not x0.commutes_with(z0)
    assert x0.commutes_with(z1)


# ---------------------------------------------------------------------------
# Frame: C^dag Z_q C must equal direct matrix conjugation.
# ---------------------------------------------------------------------------

def _random_clifford_gates(n: int, length: int, rng: random.Random):
    singles = sorted(g for g in CLIFFORD_GATES if g not in ("cx", "cz", "swap"))
    gates = []
    for _ in range(length):
        if n >= 2 and rng.random() < 0.4:
            two = rng.choice(["cx", "cz", "swap"])
            q0, q1 = rng.sample(range(n), 2)
            gates.append((two, (q0, q1)))
        else:
            gates.append((rng.choice(singles), (rng.randrange(n),)))
    return gates


def test_frame_matches_matrix_conjugation():
    rng = random.Random(1)
    for _ in range(50):
        n = rng.randint(1, 4)
        gates = _random_clifford_gates(n, rng.randint(0, 12), rng)
        # Build C = product of gates (applied in order to the state).
        C = np.eye(2 ** n, dtype=complex)
        frame = PauliFrame(n)
        for name, qubits in gates:
            if len(qubits) == 1:
                g = _embed_single(_M[name], qubits[0], n)
                frame.apply_single(name, qubits[0])
            else:
                g = _embed_two(name, qubits[0], qubits[1], n)
                frame.apply_two(name, qubits[0], qubits[1])
            C = g @ C
        for q in range(n):
            zq = _embed_single(_M["z"], q, n)
            expected = C.conj().T @ zq @ C
            got = _pauli_to_matrix(frame.z_image(q))
            assert np.allclose(got, expected), (gates, q)


# ---------------------------------------------------------------------------
# Transpilation invariants.
# ---------------------------------------------------------------------------

def test_heavyweight_count_equals_t_count():
    rng = random.Random(2)
    n = 4
    gates = _random_clifford_gates(n, 30, rng)
    # Insert T gates.
    n_t = 0
    final = []
    for g in gates:
        final.append(g)
        if rng.random() < 0.5:
            final.append(("t", (rng.randrange(n),)))
            n_t += 1
    res = transpile(final, n, omega=math.inf)
    assert res.n_t_gates == n_t
    assert res.n_cliffords == 0  # omega=inf never flushes


def test_weight_one_products_are_single_qubit():
    rng = random.Random(3)
    n = 4
    final = []
    for _ in range(60):
        if rng.random() < 0.3:
            final.append(("t", (rng.randrange(n),)))
        else:
            final.extend(_random_clifford_gates(n, 1, rng))
    res = transpile(final, n, omega=1)
    for pp in res.pauli_products:
        assert pp.weight == 1


def test_emitted_axis_matches_frame_at_emit_time():
    """A heavyweight T product equals C^dag Z_q C of the Cliffords before it."""
    rng = random.Random(4)
    n = 3
    gates = []
    C = np.eye(2 ** n, dtype=complex)
    expected_axes = []
    for _ in range(40):
        if rng.random() < 0.3:
            q = rng.randrange(n)
            zq = _embed_single(_M["z"], q, n)
            expected_axes.append(C.conj().T @ zq @ C)
            gates.append(("t", (q,)))
        else:
            cg = _random_clifford_gates(n, 1, rng)[0]
            name, qubits = cg
            if len(qubits) == 1:
                C = _embed_single(_M[name], qubits[0], n) @ C
            else:
                C = _embed_two(name, qubits[0], qubits[1], n) @ C
            gates.append(cg)
    res = transpile(gates, n, omega=math.inf)
    assert len(res.pauli_products) == len(expected_axes)
    for pp, exp in zip(res.pauli_products, expected_axes):
        assert np.allclose(_pauli_to_matrix(pp.pauli), exp)
