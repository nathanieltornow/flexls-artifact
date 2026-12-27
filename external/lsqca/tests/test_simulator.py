import os

import pytest

from lsqca.compiler.circuit import parse_qasm
from lsqca.compiler.lower import compile_circuit
from lsqca.evaluate import evaluate_benchmark, evaluate_program
from lsqca.floorplan import Conventional, PointSAM
from lsqca.isa import Instruction, Opcode
from lsqca.msf import MagicStateSupply
from lsqca.program import Program
from lsqca.simulator import Simulator


def test_msf_prefill_then_rate_limited():
    s = MagicStateSupply(n_factories=1, buffer_size=2, period=15)
    assert s.ready_time(0) == 0
    assert s.ready_time(1) == 0  # within prefill
    assert s.ready_time(2) == 15
    assert s.ready_time(3) == 30


def test_msf_parallel_factories():
    s = MagicStateSupply(n_factories=4, buffer_size=0, period=15)
    assert s.ready_time(0) == 15
    assert s.ready_time(3) == 15  # four in the first batch
    assert s.ready_time(4) == 30


def _overhead(qasm: str, design: str, factories: int = 1) -> float:
    prog = compile_circuit(parse_qasm(qasm))
    return evaluate_program("t", prog, design, n_factories=factories).overhead


def test_clifford_circuit_exposes_memory_overhead():
    # No magic states -> nothing to hide LD/ST behind -> large overhead.
    qasm = "OPENQASM 2.0;\nqreg q[16];\n" + "".join(
        f"cx q[{i}], q[{(i + 1) % 16}];\n" for i in range(64)
    )
    assert _overhead(qasm, "line") > 0.1


def test_magic_bound_circuit_conceals_memory():
    # Toffoli-heavy with one factory is magic-bound -> tiny overhead.
    qasm = "OPENQASM 2.0;\nqreg q[6];\n" + "".join(
        f"ccx q[{i%4}], q[{(i+1)%4}], q[{(i+2)%4}];\n" for i in range(60)
    )
    assert _overhead(qasm, "line", factories=1) < 0.05


def test_conventional_has_zero_overhead_by_definition():
    assert abs(_overhead("OPENQASM 2.0;\nqreg q[8];\n" +
                         "".join(f"cx q[{i}],q[{(i+1)%8}];\n" for i in range(32)),
                          "conventional")) < 1e-9


def test_disjoint_operations_are_scheduled_in_parallel():
    prog = Program([
        Instruction(Opcode.HD_M, ("q0",)),
        Instruction(Opcode.HD_M, ("q1",)),
    ])
    result = Simulator(Conventional(n=2), MagicStateSupply()).run(prog)
    assert result.makespan == 3


def test_same_target_operations_remain_ordered():
    prog = Program([
        Instruction(Opcode.HD_M, ("q0",)),
        Instruction(Opcode.PH_M, ("q0",)),
    ])
    result = Simulator(Conventional(n=1), MagicStateSupply()).run(prog)
    assert result.makespan == 5


def test_sam_bank_count_exposes_parallelism():
    prog = Program([
        Instruction(Opcode.HD_M, ("q0",)),
        Instruction(Opcode.HD_M, ("q1",)),
    ])
    one_bank = Simulator(PointSAM(n=2), MagicStateSupply()).run(prog)
    two_banks = Simulator(PointSAM(n=2, n_banks=2), MagicStateSupply()).run(prog)
    assert two_banks.makespan < one_bank.makespan


def test_cnot_loads_and_stores_one_operand():
    fp = PointSAM(n=16)
    prog = Program([Instruction(Opcode.CX, ("q0", "q15"))])
    result = Simulator(fp, MagicStateSupply()).run(prog)
    assert result.makespan > 1
    assert set(fp._pos) == {"q0", "q15"}


def test_point_is_denser_than_line():
    # Needs the QASMBench dataset, which is not vendored with this copy.
    from lsqca.evaluate import _BENCH_DIR
    qasm = os.path.join(_BENCH_DIR, "cat_n260.qasm")
    if not os.path.isfile(qasm):
        pytest.skip(f"QASMBench circuit not vendored: {qasm}")
    line = evaluate_benchmark("cat_n260", "line")
    point = evaluate_benchmark("cat_n260", "point")
    assert point.memory_density > line.memory_density > 0.5
