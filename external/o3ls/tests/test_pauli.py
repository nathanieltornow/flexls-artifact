import pytest

from o3ls.pauli import (
    MEASURE,
    PI_4,
    PI_8,
    Pauli,
    Rotation,
    bipartition_indices,
    y_count,
)


def test_from_string_and_labels():
    p = Pauli.from_string("XIZY")
    assert p.n == 4
    assert p.label_at(0) == "X"
    assert p.label_at(1) == "I"
    assert p.label_at(2) == "Z"
    assert p.label_at(3) == "Y"
    assert p.support == [0, 2, 3]
    assert p.weight == 3
    assert p.y_indices == [3]
    assert p.to_string() == "XIZY"


def test_from_dict():
    p = Pauli.from_dict(3, {0: "X", 2: "Z"})
    assert p.to_string() == "XIZ"


def test_commutation():
    x0 = Pauli.from_string("XI")
    z0 = Pauli.from_string("ZI")
    assert not x0.commutes_with(z0)  # X and Z on same qubit anticommute
    z1 = Pauli.from_string("IZ")
    assert x0.commutes_with(z1)  # disjoint supports commute
    # two-qubit operators sharing an even number of anticommuting qubits commute
    a = Pauli.from_string("XX")
    b = Pauli.from_string("ZZ")
    assert a.commutes_with(b)


def test_multiply_is_symmetric_difference():
    z = Pauli.from_string("ZII")
    x = Pauli.from_string("XII")
    y = z.multiply(x)
    assert y.to_string() == "YII"  # Z * X -> Y (phase-free)
    assert z.multiply(z).is_identity()


def test_clifford_commute_changes_support_on_anticommute():
    # T rotation about Z0, commuting an X0 pi/4 Clifford past it -> Y0
    t = Rotation(Pauli.from_string("ZI"), PI_8, +1)
    cliff = Rotation(Pauli.from_string("XI"), PI_4, +1)
    out = t.commute_clifford_past(cliff)
    assert out.pauli.to_string() == "YI"
    assert out.angle == PI_8
    # commuting Cliffords (disjoint) leaves the operator unchanged
    cliff2 = Rotation(Pauli.from_string("IZ"), PI_4, +1)
    assert t.commute_clifford_past(cliff2).pauli.to_string() == "ZI"


def test_rotation_flags():
    assert Rotation(Pauli.from_string("Z"), PI_8).needs_magic
    assert not Rotation(Pauli.from_string("Z"), PI_4).needs_magic
    assert Rotation(Pauli.from_string("Z"), MEASURE).is_measurement


def test_bipartition_odd_halves():
    b1, b2 = bipartition_indices([2, 3, 4, 5])
    assert len(b1) % 2 == 1 and len(b2) % 2 == 1
    assert sorted(b1 + b2) == [2, 3, 4, 5]
    with pytest.raises(ValueError):
        bipartition_indices([1, 2, 3])  # odd count not allowed


def test_y_count():
    assert y_count(Pauli.from_string("YYI")) == 2
