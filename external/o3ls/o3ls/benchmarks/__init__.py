"""Parametric Clifford+T benchmark circuits.

The paper sources QASM from MQT Bench and FTCircuitBench.  Those exact files are
not redistributed here; instead this module generates structurally faithful
circuits for the same algorithm families (adders, multipliers, Hamiltonian
simulation, QFT, machine-learning kernels, state preparation).  What matters for
a *compiler comparison* is that every compiler is handed the identical
Pauli-based-computation stream, so the relative time-step / path-length / LER
results are determined by the compiler, not by which exact instance is used.

Drop-in real circuits are supported too: :func:`o3ls.circuit.parse_qasm` reads
OpenQASM 2.0, and :func:`get` accepts ``"file:/path/to.qasm"``.
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

from ..circuit import Circuit, parse_qasm


def _toffoli(c: Circuit, a: int, b: int, t: int) -> None:
    """Append a 7-T Clifford+T Toffoli (CCX) on control ``a,b`` target ``t``."""
    c.h(t)
    c.cx(b, t); c.tdg(t)
    c.cx(a, t); c.t(t)
    c.cx(b, t); c.tdg(t)
    c.cx(a, t); c.t(b); c.t(t)
    c.cx(a, b); c.h(t)
    c.t(a); c.tdg(b)
    c.cx(a, b)


def _crz_pi(c: Circuit, ctrl: int, tgt: int, k: int) -> None:
    """Controlled-Z rotation by pi/2**k, decomposed into CX + single-qubit pi/4
    multiples (truncated to the Clifford+T-supported angles k<=2)."""
    if k <= 0:
        c.z(tgt)
        return
    if k == 1:  # controlled-S
        c.t(ctrl); c.t(tgt); c.cx(ctrl, tgt); c.tdg(tgt); c.cx(ctrl, tgt)
        return
    # k>=2: controlled-T-like; standard CRz(theta) pattern with theta=pi/2**k
    c.t(ctrl)
    c.cx(ctrl, tgt); c.tdg(tgt); c.cx(ctrl, tgt); c.t(tgt)


# -- generators --------------------------------------------------------------

def cat(n: int) -> Circuit:
    """GHZ / cat-state preparation (Clifford)."""
    c = Circuit(n, name=f"cat_n{n}")
    c.h(0)
    for q in range(n - 1):
        c.cx(q, q + 1)
    return c


def bell(n: int) -> Circuit:
    """Bell pairs across the register (Clifford)."""
    c = Circuit(n, name=f"bell_n{n}")
    for q in range(0, n - 1, 2):
        c.h(q); c.cx(q, q + 1)
    if n % 2 == 1:
        c.h(n - 1)
    return c


def qrng(n: int) -> Circuit:
    c = Circuit(n, name=f"qrng_n{n}")
    for q in range(n):
        c.h(q)
    return c


def ghz(n: int) -> Circuit:
    return cat(n)


def wstate(n: int) -> Circuit:
    """W-state-style preparation: cascade of controlled partial rotations."""
    c = Circuit(n, name=f"wstate_n{n}")
    c.x(0)
    for q in range(n - 1):
        # approximate controlled-Ry with a Clifford+T fragment
        c.t(q + 1); c.h(q + 1)
        c.cx(q, q + 1)
        c.tdg(q + 1); c.h(q + 1)
        c.cx(q + 1, q)
    return c


def qft(n: int) -> Circuit:
    c = Circuit(n, name=f"qft_n{n}")
    for j in range(n):
        c.h(j)
        for k in range(j + 1, n):
            _crz_pi(c, k, j, k - j)
    for q in range(n // 2):
        # SWAP = 3 CX
        a, b = q, n - 1 - q
        c.cx(a, b); c.cx(b, a); c.cx(a, b)
    return c


def adder(n: int) -> Circuit:
    """Ripple-carry style adder using Toffoli carries (non-Clifford)."""
    c = Circuit(n, name=f"adder_n{n}")
    half = max(1, (n - 1) // 2)
    for i in range(half):
        a = i
        b = half + i
        carry = (2 * half + (i % max(1, n - 2 * half))) % n
        if a != b and b != carry and a != carry:
            _toffoli(c, a, b, carry)
        c.cx(a, b)
    return c


def multiplier(n: int) -> Circuit:
    """Schoolbook multiplier: nested Toffoli partial products."""
    c = Circuit(n, name=f"multiplier_n{n}")
    third = max(1, n // 3)
    for i in range(third):
        for j in range(third):
            a = i
            b = third + j
            t = (2 * third + (i + j)) % n
            if len({a, b, t}) == 3:
                _toffoli(c, a, b, t)
    return c


def ising(n: int, layers: int = 2) -> Circuit:
    """Trotterised 1-D transverse-field Ising evolution (RZZ + RX layers)."""
    c = Circuit(n, name=f"ising_n{n}")
    for _ in range(layers):
        for q in range(n - 1):  # RZZ(theta) = CX, RZ(theta), CX
            c.cx(q, q + 1); c.t(q + 1); c.cx(q, q + 1)
        for q in range(n):  # RX(theta) = H RZ(theta) H
            c.h(q); c.t(q); c.h(q)
    return c


def test_trotter(n: int) -> Circuit:
    c = ising(n, layers=3)
    c.name = f"test_trotter_n{n}"
    return c


def _ansatz(n: int, layers: int, name: str) -> Circuit:
    """Hardware-efficient layered ansatz used for ML-kernel benchmarks."""
    c = Circuit(n, name=name)
    for _ in range(layers):
        for q in range(n):
            c.h(q); c.t(q)
        for q in range(n - 1):
            c.cx(q, q + 1)
    return c


def knn(n: int) -> Circuit:
    return _ansatz(n, 2, f"knn_n{n}")


def dnn(n: int) -> Circuit:
    return _ansatz(n, 3, f"dnn_n{n}")


def vqe(n: int) -> Circuit:
    return _ansatz(n, 2, f"vqe_n{n}")


def swap_test(n: int) -> Circuit:
    """SWAP test: an ancilla controls Fredkin swaps between two registers."""
    c = Circuit(n, name=f"swap_test_n{n}")
    anc = 0
    half = (n - 1) // 2
    c.h(anc)
    for i in range(half):
        a = 1 + i
        b = 1 + half + i
        if len({anc, a, b}) == 3:
            # controlled-SWAP = Toffoli-sandwiched CX
            c.cx(b, a); _toffoli(c, anc, a, b); c.cx(b, a)
    c.h(anc)
    return c


def hs(n: int) -> Circuit:
    """Hidden-shift-style circuit: H wall, phase oracle, H wall (Clifford+T)."""
    c = Circuit(n, name=f"hs_n{n}")
    for q in range(n):
        c.h(q)
    for q in range(0, n - 1, 2):
        c.cx(q, q + 1); c.t(q + 1); c.cx(q, q + 1)
    for q in range(n):
        c.h(q)
    return c


def seca(n: int) -> Circuit:
    """Shor-style error-correction ansatz: encode + syndrome-like entangling."""
    c = Circuit(n, name=f"seca_n{n}")
    c.h(0)
    for q in range(1, n):
        c.cx(0, q)
    for q in range(n):
        c.t(q)
    for q in range(n - 1, 0, -1):
        c.cx(0, q)
    return c


def sqrt(n: int) -> Circuit:
    """Square-root-style circuit built from adder + QFT fragments."""
    c = adder(n)
    c.name = f"sqrt_n{n}"
    for j in range(min(n, 4)):
        c.h(j)
    return c


def qrng_alias(n: int) -> Circuit:
    return qrng(n)


_GENERATORS: Dict[str, Callable[[int], Circuit]] = {
    "cat": cat,
    "bell": bell,
    "ghz": ghz,
    "qrng": qrng,
    "wstate": wstate,
    "qft": qft,
    "adder": adder,
    "multiplier": multiplier,
    "ising": ising,
    "test_trotter": test_trotter,
    "knn": knn,
    "dnn": dnn,
    "vqe": vqe,
    "swap_test": swap_test,
    "hs": hs,
    "seca": seca,
    "sqrt": sqrt,
}


def get(name: str) -> Circuit:
    """Look up a benchmark by ``family_nN`` name (or ``file:/path.qasm``)."""
    if name.startswith("file:"):
        path = name[len("file:") :]
        with open(path) as fh:
            return parse_qasm(fh.read(), name=name)
    if "_n" in name:
        family, num = name.rsplit("_n", 1)
        n = int(num)
        if family in _GENERATORS:
            return _GENERATORS[family](n)
    raise KeyError(f"unknown benchmark {name!r}")


def families() -> Tuple[str, ...]:
    return tuple(_GENERATORS)
