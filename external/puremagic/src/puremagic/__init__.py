"""PureMagic: a dynamic scheduler for lattice surgery on surface codes.

A reimplementation of the scheduling, transpilation, cultivation, and simulation
pipeline described in Hofmeyr et al., "PureMagic: A Dynamic Scheduler for Lattice
Surgery" (arXiv:2512.06484).
"""

from .layout import Footprint, circuit_footprint, make_layout
from .pauli import Pauli
from .transpile import (
    CliffordOp,
    PauliProduct,
    TranspileResult,
    measurement_depth,
    ppm_depth,
    transpile,
)

__all__ = [
    "Pauli",
    "PauliProduct",
    "CliffordOp",
    "TranspileResult",
    "transpile",
    "ppm_depth",
    "measurement_depth",
    "make_layout",
    "Footprint",
    "circuit_footprint",
]
