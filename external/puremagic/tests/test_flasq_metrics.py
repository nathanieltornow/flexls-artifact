"""FLASQ bound and metrics tests."""

from __future__ import annotations

from puremagic.circuits import lower_benchmark
from puremagic.flasq import (
    conservative_costs,
    flasq_bound,
    flasq_bounds,
    optimistic_costs,
)
from puremagic.layout import make_layout
from puremagic.metrics import efficiency, efficiency_improvement, volume


def test_metrics_basic():
    assert volume(10, 5) == 50
    assert efficiency(10, 5) == 1 / 50
    # Halving the volume gives a 100% efficiency improvement.
    assert abs(efficiency_improvement(100, 50) - 1.0) < 1e-9


def test_conservative_t_volume_formula():
    costs = conservative_costs(vcult=26, treact=1)
    assert costs.t_volume == 1.5 * 26 + 1 + 6  # = 46


def test_optimistic_below_conservative(benchmark_dataset):
    lc = lower_benchmark("Heisenberg_16", recursion_degree=1)
    n_total = make_layout(lc.n_qubits, "puremagic").n_patches
    cons, opt = flasq_bounds(lc.gates, lc.n_qubits, n_total)
    assert opt.volume < cons.volume
    assert cons.magic_states == opt.magic_states


def test_flasq_algorithm_relations(benchmark_dataset):
    lc = lower_benchmark("Heisenberg_16", recursion_degree=1)
    n_total = make_layout(lc.n_qubits, "puremagic").n_patches
    res = flasq_bound(lc.gates, lc.n_qubits, n_total, conservative_costs())
    # S = L*Q + V and L >= treact*D.
    assert abs(res.volume - (res.timesteps * res.peak_qubits + res.ancilla_volume)) < 1e-6
    assert res.timesteps >= res.depth  # treact = 1
    assert res.peak_qubits == lc.n_qubits
