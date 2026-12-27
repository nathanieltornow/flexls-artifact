"""Generator for the SELECT circuit of a 2D Heisenberg model.

SELECT applies ``U_S (sum_i |i><i| (x) |psi_i>) = sum_i |i><i| (x) P_i|psi_i>``:
for each Hamiltonian term ``P_i`` it applies that Pauli to the system register,
controlled on the control register holding the binary index ``i``. Each term is
realized as a ladder of Toffoli gates that ANDs the control bits into a temporal
ancilla, a controlled application of ``P_i`` to the system qubits, and an
uncompute of the ladder. Qubits split into three registers -- control, temporal,
system -- exactly as in the reference.

The model is the spin-1/2 Heisenberg model on a ``width x width`` square
lattice, ``H = sum_<a,b> (X_a X_b + Y_a Y_b + Z_a Z_b)`` over nearest-neighbour
edges, giving ``L = 3 * |edges|`` terms.

Reference: Kobori et al., LSQCA, HPCA 2025, Sec. II-D / VI-B (arXiv:2412.20486).
"""

from __future__ import annotations

import math

from .circuit import Circuit


def _edges(width: int) -> list[tuple[int, int]]:
    edges = []
    for r in range(width):
        for c in range(width):
            q = r * width + c
            if c + 1 < width:
                edges.append((q, q + 1))
            if r + 1 < width:
                edges.append((q, q + width))
    return edges


def select_circuit(width: int = 11) -> Circuit:
    """Build the SELECT circuit for the ``width x width`` Heisenberg model."""
    edges = _edges(width)
    terms: list[tuple[str, tuple[int, int]]] = []
    for a, b in edges:
        for pauli in ("X", "Y", "Z"):
            terms.append((pauli, (a, b)))
    n_terms = len(terms)
    n_system = width * width
    n_control = max(1, math.ceil(math.log2(n_terms)))
    n_temporal = max(1, n_control - 1)

    system0 = 0
    control0 = n_system
    temporal0 = n_system + n_control

    circ = Circuit(n_qubits=n_system + n_control + n_temporal)

    def control(k: int) -> int:
        return control0 + k

    def temporal(k: int) -> int:
        return temporal0 + k

    for i, (pauli, (a, b)) in enumerate(terms):
        # AND the control bits into a temporal ancilla via a Toffoli ladder.
        ladder = []
        if n_control == 1:
            ctrl_result = control(0)
        else:
            circ.add("ccx", [control(0), control(1), temporal(0)])
            ladder.append((control(0), control(1), temporal(0)))
            for k in range(2, n_control):
                circ.add("ccx", [control(k), temporal(k - 2), temporal(k - 1)])
                ladder.append((control(k), temporal(k - 2), temporal(k - 1)))
            ctrl_result = temporal(n_control - 2)

        # Controlled-P_i on the two system qubits of this edge.
        for sysq in (system0 + a, system0 + b):
            if pauli == "X":
                circ.add("cx", [ctrl_result, sysq])
            elif pauli == "Z":
                circ.add("cz", [ctrl_result, sysq])
            else:  # Y = S . X . Sdg conjugation, controlled
                circ.add("sdg", [sysq])
                circ.add("cx", [ctrl_result, sysq])
                circ.add("s", [sysq])

        # Uncompute the ladder.
        for c0, c1, t in reversed(ladder):
            circ.add("ccx", [c0, c1, t])

    return circ
