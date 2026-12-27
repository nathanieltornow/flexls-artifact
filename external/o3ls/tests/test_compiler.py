import statistics as st

import pytest

from o3ls import (
    compile_lapbc,
    compile_o3ls,
    compile_sparo,
    compile_spc,
)
from o3ls.benchmarks import families, get

BENCH = ["adder_n4", "ising_n26", "qft_n4", "knn_n25", "swap_test_n25", "wstate_n27"]


@pytest.mark.parametrize("name", BENCH)
def test_all_compilers_run(name):
    c = get(name)
    for fn in (compile_spc, compile_lapbc, compile_sparo, compile_o3ls):
        r = fn(c)
        assert r.time_steps > 0
        assert r.logical_error_rate >= 0.0
        assert r.board_tiles > 0


def test_o3ls_beats_spc_on_ler():
    reductions = []
    for name in BENCH:
        c = get(name)
        o = compile_o3ls(c)
        s = compile_spc(c)
        reductions.append(1 - o.logical_error_rate / s.logical_error_rate)
    # O3LS should suppress LER relative to SPC on average
    assert st.mean(reductions) > 0.2


def test_o3ls_uses_less_space_than_sparse_layout():
    # the squeezed layout always has a smaller footprint than the sparse LAPBC
    # layout (at the cost of incurring patch rotations the modules then reduce).
    for name in BENCH:
        c = get(name)
        assert compile_o3ls(c).board_tiles < compile_lapbc(c).board_tiles


def test_modules_reduce_rotation_overhead_on_squeezed_layout():
    # the squeezed layout incurs patch rotations; loose scheduling (Module 3)
    # and edge-aware mapping (Module 4) reduce them -- the paper's core mechanism.
    from o3ls import compile_circuit

    c = get("ising_n26")
    base = compile_circuit(c, layout="search", y_cancel=True, loose=False, edge_map=False)
    full = compile_circuit(c, layout="search", y_cancel=True, loose=True, edge_map=True)
    assert base.n_rotations > 0                  # squeezed layout needs rotations
    assert full.n_rotations < base.n_rotations   # modules reduce them


def test_o3ls_uses_less_space_than_sparse():
    for name in ["ising_n26", "wstate_n27", "knn_n25"]:
        c = get(name)
        assert compile_o3ls(c).board_tiles < compile_lapbc(c).board_tiles


def test_o3ls_has_shorter_paths_than_sparse():
    for name in ["ising_n26", "knn_n25", "swap_test_n25"]:
        c = get(name)
        assert compile_o3ls(c).avg_path_length < compile_lapbc(c).avg_path_length


@pytest.mark.parametrize("family", families())
def test_every_benchmark_family_compiles(family):
    c = get(f"{family}_n6")
    r = compile_o3ls(c)
    assert r.n_qubits == 6


def test_search_layout_distinguishes_circuits_with_same_name():
    """The searched layout is circuit-specific; same-named distinct circuits must
    not share a cached layout."""
    from o3ls import Circuit
    from o3ls.compiler import _SEARCH_CACHE

    a = Circuit(12, name="dup")
    a.h(0)
    for q in range(11):
        a.cx(q, q + 1)
    b = Circuit(12, name="dup")
    for q in range(12):
        b.t(q)
        b.h(q)

    _SEARCH_CACHE.clear()
    ra, rb = compile_o3ls(a), compile_o3ls(b)
    # compiling in the opposite order must give the same per-circuit results
    _SEARCH_CACHE.clear()
    rb2, ra2 = compile_o3ls(b), compile_o3ls(a)
    assert ra.logical_error_rate == ra2.logical_error_rate
    assert rb.logical_error_rate == rb2.logical_error_rate
