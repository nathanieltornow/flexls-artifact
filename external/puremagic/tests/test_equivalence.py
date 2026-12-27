"""End-to-end unitary equivalence of transpilation.

The transpiled sequence of Pauli-product rotations, flushed Clifford operations,
and the residual final frame must implement the same unitary (up to global phase)
as the original Clifford+T circuit, for any weight limit omega.
"""

from __future__ import annotations

import math
import random

import numpy as np
import pytest
from scipy.linalg import expm

from puremagic.pauli import Pauli
from puremagic.transpile import CliffordOp, PauliProduct, transpile

# Single-qubit and two-qubit gate matrices.
_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_Y = 1j * _X @ _Z
_H = (1 / math.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)
_S = np.array([[1, 0], [0, 1j]], dtype=complex)
_SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)
_T = np.array([[1, 0], [0, np.exp(1j * math.pi / 4)]], dtype=complex)
_SINGLE = {
    "h": _H, "s": _S, "sdg": _S.conj().T, "sx": _SX, "sxdg": _SX.conj().T,
    "x": _X, "y": _Y, "z": _Z, "t": _T, "tdg": _T.conj().T,
}
_PAULI = {"I": _I, "X": _X, "Z": _Z, "Y": _Y}  # (1,1) slot = Y = iXZ, matching pauli.py


def _embed_single(mat: np.ndarray, q: int, n: int) -> np.ndarray:
    out = np.array([[1]], dtype=complex)
    for j in range(n):
        out = np.kron(out, mat if j == q else _I)
    return out


def _embed_two(gate: str, q0: int, q1: int, n: int) -> np.ndarray:
    dim = 2 ** n
    out = np.zeros((dim, dim), dtype=complex)
    for basis in range(dim):
        bits = [(basis >> (n - 1 - k)) & 1 for k in range(n)]
        phase = 1.0
        if gate == "cx" and bits[q0] == 1:
            bits[q1] ^= 1
        elif gate == "cz" and bits[q0] == 1 and bits[q1] == 1:
            phase = -1.0
        elif gate == "swap":
            bits[q0], bits[q1] = bits[q1], bits[q0]
        new = 0
        for b in bits:
            new = (new << 1) | b
        out[new, basis] = phase
    return out


def _apply_gate(u: np.ndarray, name: str, qubits: tuple[int, ...], n: int) -> np.ndarray:
    if len(qubits) == 1:
        return _embed_single(_SINGLE[name], qubits[0], n) @ u
    return _embed_two(name, qubits[0], qubits[1], n) @ u


def _pauli_matrix(p: Pauli) -> np.ndarray:
    powers = {0: 1 + 0j, 1: 1j, 2: -1 + 0j, 3: -1j}
    out = np.array([[powers[p.phase]]], dtype=complex)
    for j in range(p.n):
        out = np.kron(out, _PAULI[p.pauli_on(j)])
    return out


def _original_unitary(gates, n) -> np.ndarray:
    u = np.eye(2 ** n, dtype=complex)
    for name, qubits in gates:
        u = _apply_gate(u, name, qubits, n)
    return u


def _transpiled_unitary(result, n) -> np.ndarray:
    u = np.eye(2 ** n, dtype=complex)
    for op in result.operations:
        if isinstance(op, PauliProduct):
            # pi/8 rotation about the signed Pauli axis: exp(-i pi/8 P).
            p = _pauli_matrix(op.pauli)
            u = expm(-1j * math.pi / 8 * p) @ u
        elif isinstance(op, CliffordOp):
            for name, qubits in op.gates:
                u = _apply_gate(u, name, qubits, n)
    for name, qubits in result.final_frame:  # residual frame applied last
        u = _apply_gate(u, name, qubits, n)
    return u


def _equal_up_to_phase(a: np.ndarray, b: np.ndarray) -> bool:
    overlap = np.vdot(a.ravel(), b.ravel())
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return abs(abs(overlap) / norm - 1.0) < 1e-9


def _random_circuit(n, length, rng):
    singles = ["h", "s", "sdg", "sx", "x", "y", "z"]
    gates = []
    for _ in range(length):
        r = rng.random()
        if r < 0.35:
            gates.append(("t" if rng.random() < 0.5 else "tdg", (rng.randrange(n),)))
        elif n >= 2 and r < 0.6:
            q0, q1 = rng.sample(range(n), 2)
            gates.append((rng.choice(["cx", "cz"]), (q0, q1)))
        else:
            gates.append((rng.choice(singles), (rng.randrange(n),)))
    return gates


@pytest.mark.parametrize("omega", [1, 2, math.inf])
def test_transpilation_preserves_unitary(omega):
    rng = random.Random(omega if omega != math.inf else 99)
    for _ in range(40):
        n = rng.randint(1, 4)
        gates = _random_circuit(n, rng.randint(1, 25), rng)
        result = transpile(gates, n, omega=omega)
        u_orig = _original_unitary(gates, n)
        u_trans = _transpiled_unitary(result, n)
        assert _equal_up_to_phase(u_orig, u_trans), (omega, n, gates)
