"""Routing, packing, and dependency-layer tests."""

from __future__ import annotations

from puremagic.layout import make_layout
from puremagic.scheduler import (
    DependencyTracker,
    RouteRequest,
    a_star_to_magic,
    pack_cycle,
    route_one,
    steiner_tree,
)


def _all_free(layout):
    return set(layout.routing_cells)


def test_a_star_reaches_magic():
    layout = make_layout(8, "puremagic")
    dc = layout.data_cell_of(0)
    free = _all_free(layout)
    magic = set(layout.cultivators)
    starts = list(layout.access[dc])
    res = a_star_to_magic(layout, starts, free, magic)
    assert res is not None
    cells, m = res
    assert m in layout.cultivators
    # Path is connected and ends adjacent to the data patch.
    assert any(c in layout.access[dc] for c in cells)


def test_a_star_fails_without_magic():
    layout = make_layout(8, "puremagic")
    dc = layout.data_cell_of(0)
    free = _all_free(layout)
    res = a_star_to_magic(layout, list(layout.access[dc]), free, set())
    assert res is None


def test_steiner_connects_all_terminals():
    layout = make_layout(16, "puremagic")
    data_cells = tuple({layout.data_cell_of(q) for q in (0, 5, 10)})
    free = _all_free(layout)
    magic = set(layout.cultivators)
    res = steiner_tree(layout, data_cells, free, magic)
    assert res is not None
    tree, m = res
    assert m in layout.cultivators
    # Each data patch has an access cell in the tree.
    for dc in data_cells:
        assert any(c in tree for c in layout.access[dc])


def test_pack_schedules_independent_in_parallel():
    layout = make_layout(32, "puremagic")
    free = _all_free(layout)
    magic = set(layout.cultivators)
    # Two single-operator products on distant, disjoint data patches.
    reqs = [
        RouteRequest(0, (layout.data_cell_of(0),), True),
        RouteRequest(1, (layout.data_cell_of(30),), True),
    ]
    results = pack_cycle(layout, reqs, free, magic)
    assert len(results) == 2
    # Their trees must not share patches.
    assert results[0].cells.isdisjoint(results[1].cells)
    assert results[0].magic != results[1].magic


def test_pack_respects_single_magic_supply():
    layout = make_layout(8, "puremagic")
    free = _all_free(layout)
    # Only one ready magic patch: at most one product can be scheduled.
    one_magic = {next(iter(layout.cultivators))}
    reqs = [
        RouteRequest(0, (layout.data_cell_of(0),), True),
        RouteRequest(1, (layout.data_cell_of(6),), True),
    ]
    results = pack_cycle(layout, reqs, free, one_magic)
    assert len(results) == 1


def test_dependency_layers():
    # ops on cells: A and B share cell (0,0); C is independent.
    # Use abstract cells.
    a, b, c = (0, 0), (0, 1), (5, 5)
    op_cells = [
        (a,),       # op0
        (a, b),     # op1 depends on op0 (shares a)
        (c,),       # op2 independent
        (b,),       # op3 depends on op1 (shares b)
    ]
    dep = DependencyTracker(op_cells)
    assert dep.ready() == {0, 2}
    dep.complete(0)
    assert dep.ready() == {1, 2}
    dep.complete(2)
    assert dep.ready() == {1}
    dep.complete(1)
    assert dep.ready() == {3}
    dep.complete(3)
    assert dep.all_done
