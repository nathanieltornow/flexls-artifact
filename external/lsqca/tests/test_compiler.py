from lsqca.compiler.circuit import parse_qasm
from lsqca.compiler.lower import compile_circuit
from lsqca.compiler.select import select_circuit
from lsqca.isa import Opcode

QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
creg c[3];
h q[0];
cx q[0], q[1];
ccx q[0], q[1], q[2];
measure q -> c;
"""


def test_parse_basic_qasm():
    circ = parse_qasm(QASM)
    assert circ.n_qubits == 3
    counts = circ.gate_counts()
    assert counts["h"] == 1
    assert counts["cx"] == 1
    assert counts["ccx"] == 1
    assert counts["measure"] == 3  # broadcast over the register


def test_toffoli_consumes_seven_magic_states():
    circ = parse_qasm(
        'OPENQASM 2.0;\nqreg q[3];\nccx q[0], q[1], q[2];\n'
    )
    prog = compile_circuit(circ)
    n_pm = sum(1 for i in prog if i.opcode is Opcode.PM)
    assert n_pm == 7  # standard Toffoli network has 7 T gates


def test_clifford_circuit_consumes_no_magic():
    circ = parse_qasm('OPENQASM 2.0;\nqreg q[2];\nh q[0];\ncx q[0],q[1];\n')
    prog = compile_circuit(circ)
    assert all(i.opcode is not Opcode.PM for i in prog)


def test_single_qubit_gates_use_in_memory_variants():
    circ = parse_qasm('OPENQASM 2.0;\nqreg q[1];\nh q[0];\ns q[0];\n')
    prog = compile_circuit(circ)
    ops = [i.opcode for i in prog]
    assert Opcode.HD_M in ops and Opcode.PH_M in ops
    assert Opcode.HD_C not in ops


def test_select_circuit_structure():
    circ = select_circuit(3)
    # 3x3 lattice: 2*3*2 = 12 edges, x3 Paulis = 36 terms, all Toffoli-heavy.
    counts = circ.gate_counts()
    assert counts["ccx"] > 0
    prog = compile_circuit(circ)
    assert prog.n_data_cells == circ.n_qubits
    assert any(i.opcode is Opcode.PM for i in prog)


def test_gate_macro_inlining():
    qasm = (
        "OPENQASM 2.0;\nqreg q[2];\n"
        "gate mygate a, b { h a; cx a, b; }\n"
        "mygate q[0], q[1];\n"
    )
    circ = parse_qasm(qasm)
    assert circ.gate_counts() == {"h": 1, "cx": 1}
