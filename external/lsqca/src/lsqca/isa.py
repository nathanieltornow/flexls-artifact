"""LSQCA instruction set architecture.

The instruction set abstracts logical-qubit allocation away from the program.
Operands are of three kinds:

* ``M`` -- a *memory address*: a logical-qubit variable handle living in a SAM.
  A SAM controller maps each variable to a physical cell, which moves over time.
* ``C`` -- a *register identifier*: a cell in the Computational Register (CR).
* ``V`` -- a *classical value identifier*: a measurement-outcome bit.

The two characteristic instructions are ``LD`` (load a logical qubit from SAM
into CR) and ``ST`` (store one back). Most logical operations come in a
register variant (operates on a loaded ``C`` cell) and an in-memory variant
(operates directly on a SAM address ``M`` without loading first).

Fixed latencies are in *code beats* (one beat = ``d`` syndrome-measurement
cycles for code distance ``d``). ``None`` marks a variable latency resolved by
the simulator from the floorplan geometry and runtime state.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class OperandKind(Enum):
    MEM = "M"  # SAM address (logical-qubit variable)
    REG = "C"  # computational-register cell identifier
    VAL = "V"  # classical value identifier


class Opcode(Enum):
    # Memory movement (the load/store abstraction).
    LD = "LD"
    ST = "ST"
    # Preparation.
    PZ_C = "PZ.C"
    PP_C = "PP.C"
    PM = "PM"
    PZ_M = "PZ.M"
    PP_M = "PP.M"
    # Unitary (register / in-memory).
    HD_C = "HD.C"
    PH_C = "PH.C"
    HD_M = "HD.M"
    PH_M = "PH.M"
    # Measurement (register / in-memory).
    MX_C = "MX.C"
    MZ_C = "MZ.C"
    MXX_C = "MXX.C"
    MZZ_C = "MZZ.C"
    MX_M = "MX.M"
    MZ_M = "MZ.M"
    MXX_M = "MXX.M"
    MZZ_M = "MZZ.M"
    # Control.
    SK = "SK"
    # Optimized two-qubit unitary.
    CX = "CX"


@dataclass(frozen=True)
class OpSpec:
    """Static description of an opcode: operand signature and fixed latency."""

    opcode: Opcode
    operands: tuple[OperandKind, ...]
    latency: int | None  # code beats; None == variable (resolved at sim time)
    description: str

    @property
    def is_variable(self) -> bool:
        return self.latency is None

    @property
    def is_in_memory(self) -> bool:
        """True for the in-memory variant (takes a SAM address as its target)."""
        return self.opcode.value.endswith(".M")


M = OperandKind.MEM
C = OperandKind.REG
V = OperandKind.VAL

# Table I of the reference. ``latency`` is the fixed code-beat cost; ``None`` is
# resolved by the simulator (move distance for LD/ST, magic-state wait for PM,
# decode wait for SK, load+op for in-memory unitaries/two-qubit measurements).
OPCODES: dict[Opcode, OpSpec] = {
    s.opcode: s
    for s in [
        OpSpec(Opcode.LD, (M, C), None, "Load logical qubit from SAM to CR"),
        OpSpec(Opcode.ST, (C, M), None, "Store logical qubit from CR to SAM"),
        OpSpec(Opcode.PZ_C, (C,), 0, "Zero-init a register qubit to |0>"),
        OpSpec(Opcode.PP_C, (C,), 0, "Plus-init a register qubit to |+>"),
        OpSpec(Opcode.PM, (C,), None, "Magic-init: move magic state from MSF to CR"),
        OpSpec(Opcode.PZ_M, (M,), 0, "In-memory zero-init to |0>"),
        OpSpec(Opcode.PP_M, (M,), 0, "In-memory plus-init to |+>"),
        OpSpec(Opcode.HD_C, (C,), 3, "Hadamard on a register qubit"),
        OpSpec(Opcode.PH_C, (C,), 2, "Phase gate on a register qubit"),
        OpSpec(Opcode.HD_M, (M,), None, "In-memory Hadamard"),
        OpSpec(Opcode.PH_M, (M,), None, "In-memory phase gate"),
        OpSpec(Opcode.MX_C, (C, V), 0, "Pauli-X measurement, store outcome"),
        OpSpec(Opcode.MZ_C, (C, V), 0, "Pauli-Z measurement, store outcome"),
        OpSpec(Opcode.MXX_C, (C, C, V), 1, "Pauli-XX measurement, store outcome"),
        OpSpec(Opcode.MZZ_C, (C, C, V), 1, "Pauli-ZZ measurement, store outcome"),
        OpSpec(Opcode.MX_M, (M, V), 0, "In-memory Pauli-X measurement"),
        OpSpec(Opcode.MZ_M, (M, V), 0, "In-memory Pauli-Z measurement"),
        OpSpec(Opcode.MXX_M, (C, M, V), None, "In-memory Pauli-XX measurement"),
        OpSpec(Opcode.MZZ_M, (C, M, V), None, "In-memory Pauli-ZZ measurement"),
        OpSpec(Opcode.SK, (V,), None, "Skip next instruction if value is zero"),
        OpSpec(Opcode.CX, (M, M), None, "CNOT on logical qubits"),
    ]
}

_BY_NAME: dict[str, Opcode] = {op.value: op for op in Opcode}


def opcode_from_str(name: str) -> Opcode:
    try:
        return _BY_NAME[name.upper()]
    except KeyError as exc:
        raise ValueError(f"unknown opcode {name!r}") from exc


@dataclass(frozen=True)
class Instruction:
    """A single LSQCA instruction with concrete operand symbols.

    Operand symbols are strings: register cells are arbitrary names (commonly
    ``c0``, ``c1``), SAM variables are logical-qubit names (``q0`` ...), and
    classical values are bit names (``v0`` ...). Their roles are positional,
    defined by ``OPCODES[opcode].operands``.
    """

    opcode: Opcode
    operands: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        spec = OPCODES[self.opcode]
        if len(self.operands) != len(spec.operands):
            raise ValueError(
                f"{self.opcode.value} expects {len(spec.operands)} operands "
                f"{tuple(k.value for k in spec.operands)}, got {self.operands}"
            )

    @property
    def spec(self) -> OpSpec:
        return OPCODES[self.opcode]

    def operands_of(self, kind: OperandKind) -> tuple[str, ...]:
        spec = self.spec
        return tuple(o for o, k in zip(self.operands, spec.operands) if k == kind)

    def __str__(self) -> str:
        if self.operands:
            return f"{self.opcode.value} " + " ".join(self.operands)
        return self.opcode.value

    @classmethod
    def parse(cls, line: str) -> "Instruction":
        text = line.split("#", 1)[0].strip()
        if not text:
            raise ValueError("empty instruction")
        parts = text.split()
        return cls(opcode_from_str(parts[0]), tuple(parts[1:]))
