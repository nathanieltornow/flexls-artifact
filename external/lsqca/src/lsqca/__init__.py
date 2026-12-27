"""Load/Store Quantum Computer Architecture (LSQCA).

A code-beat-accurate floorplan simulator for surface-code fault-tolerant
quantum computing. Splits the logical-qubit plane into a small Computational
Register (CR) where operations execute immediately and a near-100%-density
Scan-Access Memory (SAM) with variable-latency access, plus Magic State
Factories (MSF).

Reference: T. Kobori et al., "LSQCA: Resource-Efficient Load/Store
Architecture for Limited-Scale Fault-Tolerant Quantum Computing,"
2025 IEEE International Symposium on High-Performance Computer Architecture
(HPCA). arXiv:2412.20486.
"""

from .isa import Instruction, Opcode, OperandKind, OPCODES
from .program import Program

__all__ = ["Instruction", "Opcode", "OperandKind", "OPCODES", "Program"]

__version__ = "0.1.0"
