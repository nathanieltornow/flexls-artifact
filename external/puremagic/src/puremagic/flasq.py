"""FLASQ spacetime-volume bounds (Huggins et al., arXiv:2511.08508, Algorithm 1).

FLASQ ("FLuid allocation of surface code qubits") estimates the spacetime volume
of a circuit assuming ancilla space is a fluid resource that can be freely
rearranged.  Algorithm 1:

    V <- sum over gates of AncillaVolume(g)      # fluid ancilla volume
    M <- sum over gates of TCount(g)             # magic states consumed
    D <- MeasurementDepthBound(C)                # critical path of T layers
    Q <- MaximumQubitUsage(C)                    # peak simultaneous qubits
    A <- Ntot - Q                                # fluid ancilla available
    L <- max(V / A, treact * D)                  # logical timesteps
    S <- L * Q + V                               # spacetime volume

Per-gate fluid ancilla volumes follow Table I of the FLASQ paper (the default,
conservative model): ``H = 7``, ``S = 5.5``, ``X/Y/Z = 0``, ``CNOT/CZ = 5 *
path``, and ``T = 1.5 * vcult + treact + 6`` with measurement depth 1.  The
optimistic model lowers the routing and cultivation-packing overheads.  Following
the PureMagic evaluation we use ``vcult = 26`` blocks, ``treact = 1``, and
``Ntot`` from a PureMagic layout.
"""

from __future__ import annotations

from dataclasses import dataclass

from .layout import Layout, make_layout


@dataclass
class FlasqCosts:
    """Per-gate fluid ancilla volumes and the magic cultivation volume."""

    t_volume: float       # ancilla volume per T / T_dag
    h_volume: float
    s_volume: float
    cnot_per_path: float  # ancilla volume per unit Manhattan path for CNOT/CZ


def conservative_costs(vcult: float = 26, treact: float = 1) -> FlasqCosts:
    """Default FLASQ gate costs (Table I)."""
    return FlasqCosts(
        t_volume=1.5 * vcult + treact + 6,
        h_volume=7.0,
        s_volume=5.5,
        cnot_per_path=5.0,
    )


def optimistic_costs(vcult: float = 26, treact: float = 1) -> FlasqCosts:
    """Optimistic FLASQ gate costs: tighter cultivation packing and routing.

    The optimistic model in the FLASQ paper uses expected (rather than
    worst-case) costs and a smaller routing overhead.  We model this as a
    cultivation volume with no per-gate padding and roughly half the routing
    cost; the exact Appendix-A values are not reproduced here.
    """
    return FlasqCosts(
        t_volume=vcult + treact,
        h_volume=3.5,
        s_volume=3.0,
        cnot_per_path=2.0,
    )


@dataclass
class FlasqResult:
    timesteps: float       # L
    volume: float          # S, spacetime volume
    magic_states: int      # M
    ancilla_volume: float  # V
    depth: int             # D
    peak_qubits: int       # Q


def _t_depth(gates: list[tuple[str, tuple[int, ...]]], n_qubits: int) -> int:
    """Critical-path measurement depth: only T/T_dag contribute one layer."""
    layer = [0] * n_qubits
    for name, qubits in gates:
        weight = 1 if name in ("t", "tdg") else 0
        level = max((layer[q] for q in qubits), default=0) + weight
        for q in qubits:
            layer[q] = max(layer[q], level)
    return max(layer, default=0)


def flasq_bound(
    gates: list[tuple[str, tuple[int, ...]]],
    n_qubits: int,
    n_total: int,
    costs: FlasqCosts,
    treact: float = 1,
    layout: Layout | None = None,
) -> FlasqResult:
    """Run FLASQ Algorithm 1 on a Clifford+T gate list."""
    if layout is None:
        layout = make_layout(n_qubits, "puremagic")

    def path(q0: int, q1: int) -> int:
        a = layout.data_cell_of(q0)
        b = layout.data_cell_of(q1)
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    ancilla_volume = 0.0
    magic = 0
    for name, qubits in gates:
        if name in ("t", "tdg"):
            ancilla_volume += costs.t_volume
            magic += 1
        elif name == "h":
            ancilla_volume += costs.h_volume
        elif name in ("s", "sdg"):
            ancilla_volume += costs.s_volume
        elif name in ("cx", "cz"):
            ancilla_volume += costs.cnot_per_path * max(1, path(qubits[0], qubits[1]))
        # X/Y/Z and basis operations contribute zero volume.

    depth = _t_depth(gates, n_qubits)
    peak_qubits = n_qubits
    available = max(1, n_total - peak_qubits)
    timesteps = max(ancilla_volume / available, treact * depth)
    volume = timesteps * peak_qubits + ancilla_volume
    return FlasqResult(timesteps, volume, magic, ancilla_volume, depth, peak_qubits)


def flasq_bounds(
    gates: list[tuple[str, tuple[int, ...]]],
    n_qubits: int,
    n_total: int,
    vcult: float = 26,
    treact: float = 1,
    layout: Layout | None = None,
) -> tuple[FlasqResult, FlasqResult]:
    """Return (conservative, optimistic) FLASQ volume bounds."""
    cons = flasq_bound(
        gates, n_qubits, n_total, conservative_costs(vcult, treact), treact, layout
    )
    opt = flasq_bound(
        gates, n_qubits, n_total, optimistic_costs(vcult, treact), treact, layout
    )
    return cons, opt
