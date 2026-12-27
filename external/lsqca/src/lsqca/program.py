"""An LSQCA program: an ordered list of instructions plus its symbol tables."""

from __future__ import annotations

from dataclasses import dataclass, field

from .isa import Instruction, OperandKind


@dataclass
class Program:
    instructions: list[Instruction] = field(default_factory=list)

    def append(self, instr: Instruction) -> None:
        self.instructions.append(instr)

    def __iter__(self):
        return iter(self.instructions)

    def __len__(self) -> int:
        return len(self.instructions)

    @property
    def variables(self) -> list[str]:
        """Distinct SAM logical-qubit variables, in first-appearance order.

        This is the number of data cells ``n`` the floorplan must hold.
        """
        seen: dict[str, None] = {}
        for instr in self.instructions:
            for v in instr.operands_of(OperandKind.MEM):
                seen.setdefault(v, None)
        return list(seen)

    @property
    def registers(self) -> list[str]:
        seen: dict[str, None] = {}
        for instr in self.instructions:
            for v in instr.operands_of(OperandKind.REG):
                seen.setdefault(v, None)
        return list(seen)

    @property
    def n_data_cells(self) -> int:
        return len(self.variables)

    def to_text(self) -> str:
        return "\n".join(str(i) for i in self.instructions) + "\n"

    @classmethod
    def from_text(cls, text: str) -> "Program":
        prog = cls()
        for raw in text.splitlines():
            line = raw.split("#", 1)[0].strip()
            if line:
                prog.append(Instruction.parse(line))
        return prog
