"""O3LS: a lattice-surgery compiler with automatic layout search and loose
scheduling.

Reproduction of "O3LS: Optimizing Lattice Surgery via Automatic Layout Searching
and Loose Scheduling" (Zhu et al., arXiv:2604.15099).  The package implements the
four compiler modules (layout search, Y-synthesis, loose scheduling, edge-aware
initial mapping), an analytical layer-wise logical-error-rate model, and the
baseline compilers used for comparison.
"""

from .pauli import MEASURE, PI_4, PI_8, Pauli, Rotation
from .circuit import Circuit, parse_qasm
from .pbc import to_pbc
from .compiler import (
    Result,
    compile_circuit,
    compile_lapbc,
    compile_o3ls,
    compile_sparo,
    compile_spc,
)

__all__ = [
    "Pauli",
    "Rotation",
    "PI_4",
    "PI_8",
    "MEASURE",
    "Circuit",
    "parse_qasm",
    "to_pbc",
    "Result",
    "compile_circuit",
    "compile_o3ls",
    "compile_spc",
    "compile_lapbc",
    "compile_sparo",
]
