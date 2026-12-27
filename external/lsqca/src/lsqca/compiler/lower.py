"""Lower a Clifford+T circuit to LSQCA instructions.

Following the reference's compilation:

* Single-qubit Clifford gates use *in-memory* instructions (no load/store): ``h``
  -> ``HD.M``, ``s``/``sdg`` -> ``PH.M``.
* ``cx`` uses the optimized ``CX`` instruction; ``cz`` is ``H.CX.H``.
* ``ccx`` (Toffoli) is decomposed into the standard 2 H + 6 CNOT + 7 T network;
  each ``T``/``Tdg`` is a magic-state gadget: take a magic state (``PM``),
  Pauli-``ZZ``-measure it against the target (``MZZ.M``), read it out
  (``MX.C``), and apply a conditional ``S`` correction (``SK`` + ``PH.M``).
  Toffolis are thus the magic-state consumers that make a circuit magic-bound.
* Pauli gates (``x``/``y``/``z``/``id``) have negligible latency and are dropped.
* ``measure`` -> ``MZ.M``; ``reset`` -> ``PZ.M`` (re-init in place).

The magic state is held in a CR register cell; classical outcomes get fresh
value names. The result is a flat :class:`Program`.

Reference: Kobori et al., LSQCA, HPCA 2025, Sec. VI-A (arXiv:2412.20486).
"""

from __future__ import annotations

from ..isa import Instruction, Opcode
from ..program import Program
from .circuit import Circuit

# Standard Toffoli decomposition (Nielsen & Chuang Fig. 4.9): 2 H, 6 CX, 7 T.
def _toffoli(a: int, b: int, c: int):
    return [
        ("h", [c]),
        ("cx", [b, c]), ("tdg", [c]),
        ("cx", [a, c]), ("t", [c]),
        ("cx", [b, c]), ("tdg", [c]),
        ("cx", [a, c]), ("t", [b]), ("t", [c]),
        ("h", [c]),
        ("cx", [a, b]), ("t", [a]), ("tdg", [b]),
        ("cx", [a, b]),
    ]


class _Lowering:
    def __init__(self) -> None:
        self.prog = Program()
        self._vcount = 0
        self.magic_reg = "cm"

    def var(self, q: int) -> str:
        return f"q{q}"

    def fresh_value(self) -> str:
        v = f"v{self._vcount}"
        self._vcount += 1
        return v

    def emit(self, op: Opcode, *operands: str) -> None:
        self.prog.append(Instruction(op, tuple(operands)))

    def t_gadget(self, q: int) -> None:
        """T (or Tdg) via a magic state; sign folds into the Pauli frame."""
        tq = self.var(q)
        v = self.fresh_value()
        self.emit(Opcode.PM, self.magic_reg)             # distill/move magic
        self.emit(Opcode.MZZ_M, self.magic_reg, tq, v)   # ZZ-measure target+magic
        self.emit(Opcode.MX_C, self.magic_reg, self.fresh_value())  # read out magic
        self.emit(Opcode.SK, v)                          # conditional...
        self.emit(Opcode.PH_M, tq)                       # ...S correction

    def gate(self, name: str, qubits: list[int]) -> None:
        if name in ("id", "x", "y", "z", "barrier"):
            return  # Pauli/identity: negligible latency
        if name == "h":
            self.emit(Opcode.HD_M, self.var(qubits[0]))
        elif name in ("s", "sdg"):
            self.emit(Opcode.PH_M, self.var(qubits[0]))
        elif name in ("t", "tdg"):
            self.t_gadget(qubits[0])
        elif name == "cx":
            self.emit(Opcode.CX, self.var(qubits[0]), self.var(qubits[1]))
        elif name == "cz":
            self.emit(Opcode.HD_M, self.var(qubits[1]))
            self.emit(Opcode.CX, self.var(qubits[0]), self.var(qubits[1]))
            self.emit(Opcode.HD_M, self.var(qubits[1]))
        elif name == "ccx":
            for gname, gq in _toffoli(*qubits):
                self.gate(gname, gq)
        elif name == "measure":
            self.emit(Opcode.MZ_M, self.var(qubits[0]), self.fresh_value())
        elif name == "reset":
            self.emit(Opcode.PZ_M, self.var(qubits[0]))
        else:
            raise ValueError(f"cannot lower gate {name!r}")


def compile_circuit(circuit: Circuit) -> Program:
    lowering = _Lowering()
    for g in circuit.gates:
        lowering.gate(g.name, list(g.qubits))
    return lowering.prog
