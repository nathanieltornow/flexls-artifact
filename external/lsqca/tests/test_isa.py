import pytest

from lsqca.isa import Instruction, Opcode, OPCODES, OperandKind
from lsqca.program import Program


def test_every_opcode_has_a_spec():
    assert set(OPCODES) == set(Opcode)


def test_operand_arity_enforced():
    with pytest.raises(ValueError):
        Instruction(Opcode.LD, ("q0",))  # LD needs (M, C)
    Instruction(Opcode.LD, ("q0", "c0"))  # ok


def test_in_memory_flag():
    assert OPCODES[Opcode.HD_M].is_in_memory
    assert not OPCODES[Opcode.HD_C].is_in_memory


def test_parse_roundtrip():
    text = "LD q0 c0\nMZZ.M cm q1 v0\nSK v0\nPH.M q1\n"
    prog = Program.from_text(text)
    assert len(prog) == 4
    assert prog.instructions[1].opcode is Opcode.MZZ_M
    assert prog.to_text() == text


def test_operands_of_kind():
    instr = Instruction(Opcode.MZZ_M, ("cm", "q1", "v0"))
    assert instr.operands_of(OperandKind.MEM) == ("q1",)
    assert instr.operands_of(OperandKind.REG) == ("cm",)
    assert instr.operands_of(OperandKind.VAL) == ("v0",)


def test_program_data_cells_first_appearance_order():
    prog = Program.from_text("HD.M q2\nHD.M q0\nHD.M q2\nCX q0 q1\n")
    assert prog.variables == ["q2", "q0", "q1"]
    assert prog.n_data_cells == 3
