"""A small gate-level circuit IR and an OpenQASM 2.0 parser.

The parser flattens all quantum registers into a single index space, inlines
user-defined ``gate`` macros down to primitive gates, and keeps only the
information the LSQCA compiler needs (gate name, qubit indices, optional
parameters). It supports the subset of qelib1 that appears in the QASMBench
circuits used by the reference plus a few common extras; unsupported gates raise
so they are never silently dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Gate:
    name: str
    qubits: tuple[int, ...]
    params: tuple[float, ...] = ()


@dataclass
class Circuit:
    n_qubits: int = 0
    gates: list[Gate] = field(default_factory=list)

    def add(self, name: str, qubits, params=()) -> None:
        self.gates.append(Gate(name, tuple(qubits), tuple(params)))

    def gate_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for g in self.gates:
            counts[g.name] = counts.get(g.name, 0) + 1
        return counts


# Primitive gates the IR understands; user gates are inlined to these.
_PRIMITIVE = {
    "id", "x", "y", "z", "h", "s", "sdg", "t", "tdg",
    "cx", "cz", "ccx", "measure", "reset", "barrier",
}
# qelib1 gates rewritten to primitives at inline time.
_REWRITE = {
    "cnot": ("cx", 2),
    "tof": ("ccx", 3),
    "toffoli": ("ccx", 3),
}


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


_GATE_DEF = re.compile(
    r"\bgate\s+([A-Za-z_][\w]*)\s*(\([^)]*\))?\s*([^\{]*)\{([^}]*)\}", re.S
)


@dataclass
class _GateDef:
    params: list[str]
    qargs: list[str]
    body: list[tuple[str, list[str], list[str]]]  # (name, qargs, params) raw


class _Parser:
    def __init__(self) -> None:
        self.defs: dict[str, _GateDef] = {}
        self.qreg_offset: dict[str, int] = {}
        self.qreg_size: dict[str, int] = {}
        self.creg_size: dict[str, int] = {}
        self.n_qubits = 0
        self.circuit = Circuit()

    def parse(self, text: str) -> Circuit:
        text = _strip_comments(text)
        text = self._extract_gate_defs(text)
        for stmt in text.split(";"):
            stmt = stmt.strip()
            if stmt:
                self._statement(stmt)
        self.circuit.n_qubits = self.n_qubits
        return self.circuit

    # --- gate macro definitions -----------------------------------------
    def _extract_gate_defs(self, text: str) -> str:
        def repl(m: re.Match) -> str:
            name = m.group(1)
            params = self._csv(m.group(2))
            qargs = self._csv(m.group(3))
            body = []
            for raw in m.group(4).split(";"):
                raw = raw.strip()
                if raw:
                    body.append(self._split_call(raw))
            self.defs[name] = _GateDef(params, qargs, body)
            return ""

        return _GATE_DEF.sub(repl, text)

    @staticmethod
    def _csv(group: str | None) -> list[str]:
        if not group:
            return []
        group = group.strip().lstrip("(").rstrip(")")
        return [p.strip() for p in group.split(",") if p.strip()]

    @staticmethod
    def _split_call(stmt: str) -> tuple[str, list[str], list[str]]:
        m = re.match(r"([A-Za-z_][\w]*)\s*(\([^)]*\))?\s*(.*)", stmt, re.S)
        assert m, stmt
        head = m.group(1)
        params = _Parser._csv(m.group(2))
        rest = m.group(3).strip()
        qargs = [a.strip() for a in rest.split(",")] if rest else []
        return head, qargs, params

    # --- top-level statements -------------------------------------------
    def _statement(self, stmt: str) -> None:
        head = stmt.split()[0] if stmt.split() else ""
        if head in ("OPENQASM", "include"):
            return
        if head == "qreg":
            m = re.match(r"qreg\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]", stmt)
            assert m, stmt
            name, size = m.group(1), int(m.group(2))
            self.qreg_offset[name] = self.n_qubits
            self.qreg_size[name] = size
            self.n_qubits += size
            return
        if head == "creg":
            m = re.match(r"creg\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]", stmt)
            assert m, stmt
            self.creg_size[m.group(1)] = int(m.group(2))
            return
        if head == "measure":
            m = re.match(r"measure\s+(.+?)\s*->", stmt)
            assert m, stmt
            for q in self._resolve_qubits(m.group(1).strip()):
                self.circuit.add("measure", [q])
            return
        # Generic gate application (possibly user-defined).
        name, qargs, params = self._split_call(stmt)
        self._apply(name, qargs, [self._num(p) for p in params])

    def _apply(self, name: str, qargs: list[str], params: list[float]) -> None:
        if name in _REWRITE:
            name = _REWRITE[name][0]
        if name == "barrier":
            return
        if name in self.defs:
            self._inline(self.defs[name], qargs, params)
            return
        if name in _PRIMITIVE:
            # Broadcast over register arguments (e.g. ``h q;`` on a whole reg).
            operand_lists = [self._resolve_qubits(a) for a in qargs]
            width = max((len(o) for o in operand_lists), default=1)
            for i in range(width):
                qubits = [o[i % len(o)] for o in operand_lists]
                self.circuit.add(name, qubits, params)
            return
        raise ValueError(f"unsupported gate {name!r}")

    def _inline(self, gdef: _GateDef, qargs: list[str], params: list[float]) -> None:
        # Resolve actual qubit indices for each formal qarg (no register
        # broadcasting inside macros; each formal binds to one qubit).
        actual_q = [self._resolve_qubits(a) for a in qargs]
        width = max((len(a) for a in actual_q), default=1)
        pmap = dict(zip(gdef.params, params))
        for i in range(width):
            binding = {
                formal: actual_q[j][i % len(actual_q[j])]
                for j, formal in enumerate(gdef.qargs)
            }
            for bname, bqargs, bparams in gdef.body:
                resolved_q = [binding[q] for q in bqargs]
                resolved_p = [self._eval(p, pmap) for p in bparams]
                self._apply_indexed(bname, resolved_q, resolved_p)

    def _apply_indexed(self, name: str, qubits: list[int], params: list[float]) -> None:
        if name in _REWRITE:
            name = _REWRITE[name][0]
        if name == "barrier":
            return
        if name in self.defs:
            # Nested macro: rebind by synthesising temporary names.
            gdef = self.defs[name]
            binding = dict(zip(gdef.qargs, qubits))
            pmap = dict(zip(gdef.params, params))
            for bname, bqargs, bparams in gdef.body:
                self._apply_indexed(
                    bname,
                    [binding[q] for q in bqargs],
                    [self._eval(p, pmap) for p in bparams],
                )
            return
        if name in _PRIMITIVE:
            self.circuit.add(name, qubits, params)
            return
        raise ValueError(f"unsupported gate {name!r}")

    # --- operand / expression resolution --------------------------------
    def _resolve_qubits(self, arg: str) -> list[int]:
        arg = arg.strip()
        m = re.match(r"([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]", arg)
        if m:
            return [self.qreg_offset[m.group(1)] + int(m.group(2))]
        if arg in self.qreg_offset:  # whole-register operand: broadcast
            base = self.qreg_offset[arg]
            return [base + i for i in range(self.qreg_size[arg])]
        # A formal qarg name inside a macro is handled by binding, not here.
        raise ValueError(f"cannot resolve qubit operand {arg!r}")

    @staticmethod
    def _num(tok: str) -> float:
        return _Parser._eval(tok, {})

    @staticmethod
    def _eval(expr: str, pmap: dict[str, float]) -> float:
        expr = expr.strip()
        if expr in pmap:
            return pmap[expr]
        safe = {"pi": 3.141592653589793, **pmap}
        try:
            return float(eval(expr, {"__builtins__": {}}, safe))  # noqa: S307
        except Exception:
            return 0.0


def parse_qasm(text: str) -> Circuit:
    return _Parser().parse(text)


def parse_qasm_file(path: str) -> Circuit:
    with open(path, "r", encoding="utf-8") as f:
        return parse_qasm(f.read())
