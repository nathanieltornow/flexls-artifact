from o3ls.circuit import Circuit, parse_qasm
from o3ls.pbc import split_instructions, to_pbc


def test_clifford_only_yields_only_measurements():
    c = Circuit(3, name="ghz")
    c.h(0).cx(0, 1).cx(1, 2)
    stream = to_pbc(c)
    t, m = split_instructions(stream)
    assert t == []  # no T gates -> no pi/8 rotations
    assert len(m) == 3  # terminating Z measurement per qubit


def test_t_gates_become_pi8_rotations():
    c = Circuit(1, name="t")
    c.t(0)
    t, m = split_instructions(to_pbc(c))
    assert len(t) == 1 and t[0].is_t
    assert len(m) == 1


def test_clifford_commutation_makes_measurements_multiqubit():
    # measuring after a CX chain produces multi-qubit measurement operators
    c = Circuit(2, name="cx")
    c.h(0).cx(0, 1).measure(0).measure(1)
    _, m = split_instructions(to_pbc(c))
    assert any(op.pauli.weight > 1 for op in m)


def test_parse_qasm_basic():
    text = """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[2];
    creg c[2];
    h q[0];
    cx q[0],q[1];
    t q[1];
    rz(pi/4) q[0];
    measure q[0] -> c[0];
    """
    c = parse_qasm(text, name="parsed")
    assert c.n == 2
    names = [g.name for g in c.gates]
    assert "H" in names and "CX" in names and "T" in names
    assert "MEASURE" in names


def test_pbc_op_qubit_count_consistent():
    c = Circuit(4, name="mix")
    c.h(0).t(0).cx(0, 1).t(2).cx(2, 3)
    for op in to_pbc(c):
        assert op.pauli.n == 4


def test_pbc_tableau_matches_reference_commutation():
    """The linear-time tableau transpilation must match the direct (quadratic)
    Clifford-commutation algorithm on random Clifford+T circuits."""
    import random
    from collections import Counter

    from o3ls.pauli import MEASURE, PI_8, Pauli, Rotation
    from o3ls.pbc import _PAULI_GATES, _gate_to_rotations

    def reference(circuit):
        n = circuit.n
        rots, measured = [], set()
        for g in circuit.gates:
            if g.name in _PAULI_GATES:
                continue
            if g.name == "MEASURE":
                rots.append(Rotation(Pauli.from_dict(n, {g.qubits[0]: "Z"}), MEASURE, +1))
                measured.add(g.qubits[0])
                continue
            rots.extend(_gate_to_rotations(g.name, g.qubits, n))
        for q in range(n):
            if q not in measured:
                rots.append(Rotation(Pauli.from_dict(n, {q: "Z"}), MEASURE, +1))
        pending, out = [], []
        for r in rots:
            if r.is_clifford:
                pending.append(r)
                continue
            new = r
            for c in reversed(pending):
                new = new.commute_clifford_past(c)
            out.append(new)
        return out

    def signature(stream):
        return (
            Counter(r.pauli.to_string() for r in stream if r.angle == PI_8),
            Counter(r.pauli.to_string() for r in stream if r.angle == MEASURE),
        )

    rng = random.Random(7)
    gates = ["H", "S", "SDG", "T", "TDG", "X", "Y", "Z", "CX", "MEASURE"]
    for _ in range(60):
        n = rng.randint(2, 6)
        c = Circuit(n)
        for _ in range(rng.randint(5, 40)):
            g = rng.choice(gates)
            if g == "CX":
                a, b = rng.sample(range(n), 2)
                c.add("CX", a, b)
            else:
                c.add(g, rng.randrange(n))
        assert signature(to_pbc(c)) == signature(reference(c))


def test_qasm_rotations_decompose_to_correct_unitary():
    """rx / ry / rz at pi/4 multiples must parse to the intended rotation."""
    import math

    import numpy as np

    gate = {
        "H": (np.array([[0, 1], [1, 0]]) + np.array([[1, 0], [0, -1]])) / np.sqrt(2),
        "S": np.diag([1, 1j]).astype(complex),
        "SDG": np.diag([1, -1j]).astype(complex),
        "T": np.diag([1, np.exp(1j * np.pi / 4)]),
        "TDG": np.diag([1, np.exp(-1j * np.pi / 4)]),
    }

    def unitary(circuit):
        u = np.eye(2, dtype=complex)
        for g in circuit.gates:
            u = gate[g.name] @ u
        return u

    def equal_up_to_phase(a, b):
        idx = np.unravel_index(np.argmax(np.abs(a)), a.shape)
        return abs(b[idx]) > 1e-12 and np.allclose(a, (a[idx] / b[idx]) * b, atol=1e-8)

    th = math.pi / 4
    rx = np.array([[math.cos(th / 2), -1j * math.sin(th / 2)],
                   [-1j * math.sin(th / 2), math.cos(th / 2)]])
    ry = np.array([[math.cos(th / 2), -math.sin(th / 2)],
                   [math.sin(th / 2), math.cos(th / 2)]], dtype=complex)
    rz = np.diag([np.exp(-1j * th / 2), np.exp(1j * th / 2)])
    for op, target in (("rx", rx), ("ry", ry), ("rz", rz)):
        circ = parse_qasm(f"qreg q[1];\n{op}({th}) q[0];\n")
        assert equal_up_to_phase(unitary(circ), target), op
