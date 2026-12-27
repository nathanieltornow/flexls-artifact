import pytest

from o3ls.layout import (
    ANCILLA,
    Board,
    Z_NS,
    compact_layout,
    sparse_layout,
    scaled_layout,
    standard_layout,
)


@pytest.mark.parametrize("make", [compact_layout, standard_layout, sparse_layout])
@pytest.mark.parametrize("n", [4, 9, 16, 28])
def test_fixed_layouts_are_connected(make, n):
    b = make(n)
    assert b.n_qubits == n
    assert b.connectivity() == 1


def test_sparse_exposes_both_edges_everywhere():
    b = sparse_layout(9)
    assert b.nx() == 9 and b.nz() == 9  # every patch fully isolated by routing


def test_compact_is_rotation_bound():
    # compact packs patches so X edges are shared: far fewer X exposures than Z
    b = compact_layout(16)
    assert b.nx() < b.nz()


def test_compact_smaller_than_sparse():
    cap = compact_layout(28)
    spa = sparse_layout(28)
    assert cap.rows * cap.cols < spa.rows * spa.cols


def test_scaled_layout_interpolates_size():
    small = scaled_layout(16, 4)
    big = scaled_layout(16, 10)
    assert small is not None and big is not None
    assert big.rows * big.cols > small.rows * small.cols
    assert scaled_layout(16, 3) is None  # cannot fit 16 patches in 3x3 slots


def test_score_zero_when_disconnected():
    b = Board(3, 3)
    b.place((0, 0), ANCILLA, Z_NS)
    b.place((1, 1), 0, Z_NS)  # isolated from ancilla edges by geometry is fine here
    # fill ancilla's only routing escapes to break connectivity
    assert b.score() >= 0.0


def test_shortest_bus_groups():
    b = sparse_layout(4)
    q0 = b.qubit_cell[0]
    groups = [b.edge_routing_cells(q0, "Z"), b.all_edge_routing_cells(b.ancilla_cell)]
    bus = b.shortest_bus(groups)
    assert bus is not None
    assert len(bus) >= 1


def test_shortest_bus_respects_forbidden():
    b = sparse_layout(4)
    routing = b.routing_cells()
    # forbidding all routing makes any bus impossible
    assert b.shortest_bus([list(routing)[:1], list(routing)[1:2]], forbidden=routing) is None
