from o3ls.benchmarks import get
from o3ls.layout_search import design_layout
from o3ls.mapping import apply_mapping, edge_aware_mapping, trivial_mapping
from o3ls.pbc import to_pbc
from o3ls.pdag import PDAG
from o3ls.scheduling import schedule
from o3ls.ysynth import synthesize, y_decompose
from o3ls.pauli import PI_8, Pauli, Rotation


# -- Module 1 ----------------------------------------------------------------

def test_design_layout_connected_and_holds_all_qubits():
    for n in [4, 9, 16, 25]:
        b = design_layout(n)
        assert b.n_qubits == n
        assert b.connectivity() == 1


# -- Module 2 ----------------------------------------------------------------

def test_y_decompose_removes_y():
    rot = Rotation(Pauli.from_string("YYZ"), PI_8, +1)
    out = y_decompose(rot)
    # the core operator must be Y-free
    cores = [r for r in out if r.angle == PI_8]
    assert len(cores) == 1
    assert cores[0].pauli.y_indices == []


def _kron(mats):
    import numpy as np

    out = np.array([[1.0 + 0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def _pauli_matrix(pauli):
    import numpy as np

    single = {
        "I": np.eye(2, dtype=complex),
        "X": np.array([[0, 1], [1, 0]], dtype=complex),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.array([[1, 0], [0, -1]], dtype=complex),
    }
    return _kron([single[pauli.label_at(q)] for q in range(pauli.n)])


def _rotation_matrix(rot):
    import numpy as np

    angle = {PI_8: np.pi / 8, "pi/4": np.pi / 4}[rot.angle] * rot.sign
    p = _pauli_matrix(rot.pauli)
    return np.cos(angle) * np.eye(p.shape[0]) - 1j * np.sin(angle) * p


def _equal_up_to_phase(a, b, tol=1e-8):
    import numpy as np

    idx = np.unravel_index(np.argmax(np.abs(a)), a.shape)
    if abs(b[idx]) < 1e-12:
        return False
    return np.allclose(a, (a[idx] / b[idx]) * b, atol=tol)


def test_y_decompose_preserves_unitary():
    """The Y-free decomposition must reproduce exp(-i P theta) up to global phase,
    for odd and even Y counts and both rotation signs."""
    import numpy as np
    from o3ls.pauli import PI_4

    for s in ["Y", "XY", "YY", "YYZ", "YZYX", "YYYY", "YXYXY", "XYZYX"]:
        pauli = Pauli.from_string(s)
        for angle in (PI_8, PI_4):
            for sign in (+1, -1):
                rot = Rotation(pauli, angle, sign)
                seq = y_decompose(rot)
                u = np.eye(2 ** pauli.n, dtype=complex)
                for r in seq:  # list is in time order: index 0 applied first
                    u = _rotation_matrix(r) @ u
                assert _equal_up_to_phase(u, _rotation_matrix(rot)), s


def test_y_decompose_passthrough_without_y():
    rot = Rotation(Pauli.from_string("XZ"), PI_8, +1)
    assert y_decompose(rot) == [rot]


def test_cancellation_never_increases_length_and_keeps_t_count():
    for name in ["swap_test_n7", "adder_n4", "ising_n6"]:
        stream = to_pbc(get(name))
        naive = synthesize(stream, cancel=False)
        canc = synthesize(stream, cancel=True)
        assert len(canc) <= len(naive)
        # T (pi/8) operators are never cancelled, only the Clifford conjugators
        assert sum(r.is_t for r in canc) == sum(r.is_t for r in naive)


# -- Module 4 ----------------------------------------------------------------

def test_edge_aware_mapping_is_a_permutation():
    stream = synthesize(to_pbc(get("ising_n6")), cancel=True)
    board = design_layout(6)
    pdag = PDAG(stream)
    m = edge_aware_mapping(board, pdag)
    assert sorted(m.keys()) == list(range(6))
    assert len(set(m.values())) == 6
    mapped = apply_mapping(board, m)
    assert mapped.connectivity() == 1


def test_trivial_mapping_covers_all_qubits():
    stream = synthesize(to_pbc(get("ising_n6")), cancel=True)
    board = design_layout(6)
    m = trivial_mapping(board, PDAG(stream))
    assert sorted(m.keys()) == list(range(6))


# -- Module 3 ----------------------------------------------------------------

def test_scheduler_consumes_all_ops_and_metrics_nonneg():
    for name in ["adder_n4", "ising_n6", "qft_n4", "cat_n10", "swap_test_n7"]:
        stream = synthesize(to_pbc(get(name)), cancel=True)
        board = design_layout(get(name).n)
        pdag = PDAG(stream)
        board = apply_mapping(board, edge_aware_mapping(board, pdag))
        sched = schedule(board, stream, loose=True)
        assert sched.time_steps >= 0
        assert sched.path_length >= 0
        # a circuit with operations must schedule at least one measurement layer
        if any(not r.pauli.is_identity() for r in stream):
            assert sched.n_measure_layers >= 1


def test_loose_uses_no_more_rotations_than_static():
    stream = synthesize(to_pbc(get("ising_n6")), cancel=True)
    board = design_layout(6)
    pdag = PDAG(stream)
    board = apply_mapping(board, edge_aware_mapping(board, pdag))
    loose = schedule(board.copy(), stream, loose=True)
    static = schedule(board.copy(), stream, loose=False)
    assert loose.n_rotations <= static.n_rotations
