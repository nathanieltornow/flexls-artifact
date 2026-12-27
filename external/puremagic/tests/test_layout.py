"""Layout geometry and patch-count scaling tests."""

from __future__ import annotations

import math

from puremagic.layout import PatchType, make_layout


def test_eight_qubit_layout_counts():
    bus = make_layout(8, "bus")
    pm = make_layout(8, "puremagic")
    assert bus.n_data_patches == 4
    assert pm.n_data_patches == 4
    # PureMagic eliminates the peripheral magic ring -> strictly fewer patches.
    assert pm.n_patches < bus.n_patches
    # Every data patch is reachable from at least one routing cell.
    for layout in (bus, pm):
        for cell in layout.data_cells:
            assert layout.access[cell]


def test_cultivator_scaling():
    """Bus cultivators scale with perimeter; PureMagic with area."""
    bus = make_layout(200, "bus")
    pm = make_layout(200, "puremagic")
    # PureMagic has many more cultivating patches for the same data.
    assert pm.n_cultivators > 3 * bus.n_cultivators


def test_puremagic_fewer_qubits_fraction():
    """PureMagic uses fewer total patches across sizes (paper: 19%-80% fewer)."""
    for n in (8, 18, 50, 128, 250):
        bus = make_layout(n, "bus")
        pm = make_layout(n, "puremagic")
        frac = 1 - pm.n_patches / bus.n_patches
        assert 0.1 < frac < 0.85


def test_footprint_breakdown():
    bus = make_layout(8, "bus").footprint()
    pm = make_layout(8, "puremagic").footprint()
    # The breakdown sums to the total patch count, the space footprint N.
    assert bus.data_patches + bus.ancilla_patches + bus.magic_patches == bus.total_patches
    assert pm.magic_patches == 0  # PureMagic has no dedicated magic ring
    assert pm.total_patches < bus.total_patches
    assert pm.physical_qubits(17) == pm.total_patches * 2 * 17 ** 2


def test_two_qubits_share_data_patch():
    pm = make_layout(8, "puremagic")
    assert pm.data_cell_of(0) == pm.data_cell_of(1)
    assert pm.data_cell_of(0) != pm.data_cell_of(2)


def test_routing_cells_connected():
    """The routing graph (ancilla+magic) is connected, so any pair can route."""
    pm = make_layout(32, "puremagic")
    start = next(iter(pm.routing_cells))
    seen = {start}
    stack = [start]
    while stack:
        cur = stack.pop()
        for nb in pm.routing_neighbors(cur):
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    assert seen == set(pm.routing_cells)


def test_bus_layout_matches_paper_patch_counts():
    """Fig. 4's eight-qubit bus example: four 2x1 data patches (8 tiles) in a
    5x7 mesh (27 bus tiles) ringed by 24 magic cultivators, corners omitted."""
    bus = make_layout(8, "bus")
    assert (bus.rows, bus.cols) == (7, 9)
    assert bus.n_data_cells == 8
    assert bus.n_data_patches == 4
    assert bus.n_ancilla == 27
    assert bus.n_magic == 24
    assert bus.n_patches == 59
    pm = make_layout(8, "puremagic")
    assert (pm.rows, pm.cols) == (5, 7)
    assert pm.n_patches == 35
    assert pm.n_magic == 0
