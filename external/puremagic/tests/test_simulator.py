"""Simulator mechanics and PureMagic-vs-bus integration checks."""

from __future__ import annotations

import math

import numpy as np

from puremagic.circuits import lower_benchmark
from puremagic.layout import make_layout
from puremagic.pauli import Pauli
from puremagic.simulator import SimConfig, simulate
from puremagic.transpile import PauliProduct, TranspileResult


def _toy_products(n_qubits: int, supports: list[list[int]]) -> TranspileResult:
    ops = []
    for sup in supports:
        label = "".join("Z" if q in sup else "I" for q in range(n_qubits))
        ops.append(PauliProduct(Pauli.from_label(label)))
    return TranspileResult(n_qubits, ops, omega=1.0)


def test_volume_and_efficiency_consistent():
    tr = _toy_products(4, [[0], [1], [2], [3]] * 5)
    res = simulate(tr, "puremagic", SimConfig(model_t_failures=False, seed=0))
    assert res.volume == res.n_patches * res.cycles
    assert math.isclose(res.efficiency, 1.0 / res.volume)
    assert res.n_products == 20
    # At least the 20 consumed magic states were delivered and recorded.
    assert len(res.cultivation_times) >= 20


def test_magic_always_ready_is_faster():
    tr = _toy_products(8, [[q] for q in range(8)] * 10)
    slow = simulate(tr, "puremagic", SimConfig(model_t_failures=False, seed=0))
    fast = simulate(
        tr, "puremagic", SimConfig(model_t_failures=False, magic_always_ready=True, seed=0)
    )
    assert fast.cycles < slow.cycles


def test_fixed_cultivation_cycles_is_deterministic():
    tr = _toy_products(6, [[q] for q in range(6)] * 8)
    cfg = lambda s: SimConfig(model_t_failures=False, fixed_cultivation_cycles=2.0, seed=s)
    a = simulate(tr, "puremagic", cfg(1))
    b = simulate(tr, "puremagic", cfg(7))
    # No exponential variance: every cultivation takes exactly two cycles and the
    # result is identical regardless of seed.
    assert set(a.cultivation_times) == {2}
    assert a.cycles == b.cycles and a.volume == b.volume


def test_deterministic_under_seed():
    tr = _toy_products(6, [[0, 1], [2, 3], [4, 5]] * 8)
    a = simulate(tr, "bus", SimConfig(seed=42))
    b = simulate(tr, "bus", SimConfig(seed=42))
    assert a.cycles == b.cycles and a.volume == b.volume


def test_puremagic_beats_bus_efficiency(benchmark_dataset):
    lc = lower_benchmark("QV_8", recursion_degree=1)
    from puremagic.transpile import transpile

    tr = transpile(lc.gates, lc.n_qubits, omega=1)
    cfg = SimConfig(model_t_failures=False, seed=1)
    pm = simulate(tr, "puremagic", cfg)
    bus = simulate(tr, "bus", cfg)
    assert pm.efficiency > bus.efficiency


def test_bus_cultivation_matches_raw_distribution(benchmark_dataset):
    """Dedicated magic patches see the untruncated cultivation distribution."""
    lc = lower_benchmark("QFT_16", recursion_degree=1)
    from puremagic.transpile import transpile

    tr = transpile(lc.gates, lc.n_qubits, omega=1)
    bus = simulate(tr, "bus", SimConfig(model_t_failures=False, seed=1))
    # Raw exponential mean is 26 cycles; bus routing should be close.
    assert 22 < np.mean(bus.cultivation_times) < 30


def test_tfailure_correction_overhead(benchmark_dataset):
    """50% of products need an S correction: multi-patch corrections hold one
    cycle, single-patch corrections (single-qubit Cliffords) hold three, so the
    volume loss sits near 1/3 for heavyweight streams and above it at omega=1
    where every correction is single-patch."""
    lc = lower_benchmark("QFT_16", recursion_degree=1)
    from puremagic.transpile import transpile

    tr = transpile(lc.gates, lc.n_qubits, omega=math.inf)
    base = simulate(tr, "puremagic", SimConfig(model_t_failures=False, seed=1))
    withf = simulate(tr, "puremagic", SimConfig(model_t_failures=True, seed=1))
    loss = 1 - base.volume / withf.volume
    assert 0.30 < loss < 0.45

    tr1 = transpile(lc.gates, lc.n_qubits, omega=1)
    base1 = simulate(tr1, "puremagic", SimConfig(model_t_failures=False, seed=1))
    withf1 = simulate(tr1, "puremagic", SimConfig(model_t_failures=True, seed=1))
    loss1 = 1 - base1.volume / withf1.volume
    assert loss < loss1 < 0.65


def test_cultivation_truncation_puremagic_below_bus(benchmark_dataset):
    """PureMagic interruption truncates cultivation times below bus routing."""
    lc = lower_benchmark("QV_8", recursion_degree=1)
    from puremagic.transpile import transpile

    tr = transpile(lc.gates, lc.n_qubits, omega=1)
    cfg = SimConfig(model_t_failures=False, seed=1)
    pm = simulate(tr, "puremagic", cfg)
    bus = simulate(tr, "bus", cfg)
    assert np.median(pm.cultivation_times) < np.median(bus.cultivation_times)
