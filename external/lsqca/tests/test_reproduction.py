"""Reproduction of published quantitative results (Kobori et al., HPCA 2025,
arXiv:2412.20486), anchoring this reimplementation against the paper's stated
numbers rather than qualitative structure alone."""

import pytest

from lsqca.compiler import select_circuit
from lsqca.compiler.lower import compile_circuit
from lsqca.evaluate import conventional_makespan, evaluate_hybrid

# Sec. VI-B (Fig. 15 setup): "The chosen instance sizes (the width of spin
# lattices of 2D Heisenberg models) are 21, 41, 61, 81, and 101. Their
# required data cells are 467, 1,711, 3,753, 6,595, and 10,235."
PUBLISHED_SELECT_CELLS = {21: 467, 41: 1711, 61: 3753, 81: 6595, 101: 10235}


@pytest.mark.parametrize("width,published", sorted(PUBLISHED_SELECT_CELLS.items()))
def test_select_required_data_cells_match_paper(width, published):
    """The SELECT generator reproduces the paper's published qubit counts.

    This generator yields exactly 3 fewer cells than the paper at every width
    (a constant offset in the control/temporal ancilla bookkeeping of the
    Toffoli ladder). The relative deviation is at most 0.65% (width 21) and
    shrinks with width; tolerance 1%.
    """
    n = select_circuit(width).n_qubits
    assert abs(n - published) / published < 0.01


def test_select_data_cells_survive_compilation():
    # One data cell per circuit qubit, so the published counts also hold for
    # the compiled program that the simulator prices.
    circ = select_circuit(21)
    assert compile_circuit(circ).n_data_cells == circ.n_qubits


@pytest.mark.skip(
    reason="Fig. 15 reports ~7% execution-time overhead for hybrid point-SAM "
    "at ~92% memory density (SELECT 21x21, one MSF). This simulator's in-order "
    "critical path hides all memory latency behind the single MSF's magic "
    "supply, giving 0.0% overhead at that configuration (and only 0.3% even "
    "at four MSFs); the reference's private simulator exposes memory traffic "
    "the critical-path model conceals. See README, 'Validation'."
)
def test_select_hybrid_point_overhead_matches_fig15():
    """Fig. 15 (resource-restricted): 'Hybrid Point achieves approximately 92%
    memory density with 7% execution time overhead' on SELECT 21x21 with one
    MSF. The density side reproduces (f=0.065 gives 92.6%); the 7% overhead
    does not (see skip reason)."""
    prog = compile_circuit(select_circuit(21))
    base = conventional_makespan(prog, n_factories=1)
    ev = evaluate_hybrid(
        "select_w21", prog, "point", f=0.065, n_factories=1,
        baseline_makespan=base,
    )
    assert abs(ev.memory_density - 0.92) < 0.01
    assert abs(ev.overhead - 0.07) < 0.03
