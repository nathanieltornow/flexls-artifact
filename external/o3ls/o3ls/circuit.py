"""Clifford+T circuits and a small OpenQASM 2.0 reader.

The compiler front-end accepts circuits expressed in the gate set
``{H, S, Sdg, T, Tdg, X, Y, Z, CX}`` plus measurement.  Higher-level gates from
OpenQASM are decomposed into this set on the fly (e.g. ``rz`` multiples of
``pi/4`` become ``S``/``T`` chains; arbitrary ``rz`` is rejected because the
front-end assumes the program has already been synthesised into Clifford+T, as
the paper does with GridSynth).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import List, Tuple

# Single-qubit Clifford+T generators and the two-qubit CX.
SINGLE = {"H", "S", "SDG", "T", "TDG", "X", "Y", "Z"}


@dataclass
class Gate:
    name: str
    qubits: Tuple[int, ...]

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"{self.name} {','.join(map(str, self.qubits))}"


@dataclass
class Circuit:
    """An ordered list of Clifford+T gates over ``n`` qubits."""

    n: int
    gates: List[Gate] = field(default_factory=list)
    name: str = "circuit"

    # -- builders ------------------------------------------------------------
    def add(self, name: str, *qubits: int) -> "Circuit":
        name = name.upper()
        if name in SINGLE:
            if len(qubits) != 1:
                raise ValueError(f"{name} takes 1 qubit")
        elif name == "CX":
            if len(qubits) != 2:
                raise ValueError("CX takes 2 qubits")
        elif name == "MEASURE":
            if len(qubits) != 1:
                raise ValueError("MEASURE takes 1 qubit")
        else:
            raise ValueError(f"unsupported gate {name}")
        for q in qubits:
            if not 0 <= q < self.n:
                raise ValueError(f"qubit {q} out of range for n={self.n}")
        self.gates.append(Gate(name, tuple(qubits)))
        return self

    # convenience wrappers
    def h(self, q: int) -> "Circuit":
        return self.add("H", q)

    def s(self, q: int) -> "Circuit":
        return self.add("S", q)

    def sdg(self, q: int) -> "Circuit":
        return self.add("SDG", q)

    def t(self, q: int) -> "Circuit":
        return self.add("T", q)

    def tdg(self, q: int) -> "Circuit":
        return self.add("TDG", q)

    def x(self, q: int) -> "Circuit":
        return self.add("X", q)

    def y(self, q: int) -> "Circuit":
        return self.add("Y", q)

    def z(self, q: int) -> "Circuit":
        return self.add("Z", q)

    def cx(self, c: int, t: int) -> "Circuit":
        return self.add("CX", c, t)

    def measure(self, q: int) -> "Circuit":
        return self.add("MEASURE", q)

    # -- stats ---------------------------------------------------------------
    @property
    def t_count(self) -> int:
        return sum(1 for g in self.gates if g.name in ("T", "TDG"))

    def __len__(self) -> int:
        return len(self.gates)


# -- OpenQASM 2.0 reader -----------------------------------------------------

_NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"


def _rz_to_gates(theta: float, q: int) -> List[Gate]:
    """Decompose ``rz(theta)`` into S/T chains when ``theta`` is a pi/4 multiple."""
    k = theta / (math.pi / 4.0)
    rk = round(k)
    if abs(k - rk) > 1e-6:
        raise ValueError(f"rz({theta}) is not a multiple of pi/4; pre-synthesise to Clifford+T")
    rk %= 8
    # rz(pi/4) == T (up to global phase); build with T (rk>0) or TDG (rk<0).
    out: List[Gate] = []
    step = "T" if rk <= 4 else "TDG"
    count = rk if rk <= 4 else 8 - rk
    for _ in range(count):
        out.append(Gate(step, (q,)))
    return out


def parse_qasm(text: str, name: str = "circuit") -> Circuit:
    """Parse a restricted OpenQASM 2.0 program into a :class:`Circuit`.

    Supports a single quantum register, the Clifford+T gate set, ``cx``,
    ``rz``/``rx``/``ry`` at pi/4 multiples, ``measure``, ``barrier`` (ignored),
    and gate aliases ``cnot``, ``tdg``, ``sdg``.  Classical registers and
    conditionals are ignored.
    """
    qubits = 0
    qreg = None
    gates: List[Gate] = []

    def idx(token: str) -> int:
        m = re.match(rf"{re.escape(qreg)}\[(\d+)\]", token.strip())
        if not m:
            raise ValueError(f"unknown qubit reference {token!r}")
        return int(m.group(1))

    for raw in text.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line or line.startswith(("OPENQASM", "include", "creg", "barrier")):
            continue
        line = line.rstrip(";").strip()
        if not line:
            continue
        m = re.match(r"qreg\s+(\w+)\[(\d+)\]", line)
        if m:
            qreg = m.group(1)
            qubits = int(m.group(2))
            continue
        # gate with optional (param) and comma-separated args
        m = re.match(r"(\w+)(?:\(([^)]*)\))?\s+(.*)", line)
        if not m:
            continue
        op, param, args = m.group(1).lower(), m.group(2), m.group(3)
        operands = [a.strip() for a in args.split(",") if a.strip()]
        if op in ("h", "s", "t", "x", "y", "z"):
            gates.append(Gate(op.upper(), (idx(operands[0]),)))
        elif op in ("sdg", "tdg"):
            gates.append(Gate(op.upper(), (idx(operands[0]),)))
        elif op in ("cx", "cnot"):
            gates.append(Gate("CX", (idx(operands[0]), idx(operands[1]))))
        elif op == "measure":
            gates.append(Gate("MEASURE", (idx(operands[0]),)))
        elif op in ("rz", "rx", "ry"):
            theta = _eval_angle(param)
            q = idx(operands[0])
            if op == "rx":
                gates.append(Gate("H", (q,)))
                gates.extend(_rz_to_gates(theta, q))
                gates.append(Gate("H", (q,)))
            elif op == "ry":
                # RY(theta) = S H RZ(theta) H Sdg, i.e. in time order (first gate
                # applied first): Sdg, H, RZ, H, S.
                gates.extend([Gate("SDG", (q,)), Gate("H", (q,))])
                gates.extend(_rz_to_gates(theta, q))
                gates.extend([Gate("H", (q,)), Gate("S", (q,))])
            else:
                gates.extend(_rz_to_gates(theta, q))
        # everything else (custom gates) is ignored
    c = Circuit(qubits, gates, name=name)
    return c


def _eval_angle(expr: str) -> float:
    """Evaluate a QASM angle expression like ``pi/4`` or ``3*pi/8``."""
    expr = expr.replace("pi", str(math.pi))
    if not re.fullmatch(r"[0-9eE+\-*/.() ]*", expr):
        raise ValueError(f"unsafe angle expression {expr!r}")
    return float(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307 - sanitised above
