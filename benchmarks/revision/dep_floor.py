"""Dependency floor of a Clifford+T QASM circuit, as the paper defines it:
the critical path with CX, T, and S at one logical round each and H free.

    python dep_floor.py <circuit.qasm>
"""
import re
import sys

ONE_ROUND = {"cx", "t", "tdg", "s", "sdg"}

depth = {}
for line in open(sys.argv[1]):
    m = re.match(r"(\w+) (.*);", line)
    if not m or m.group(1) in ("OPENQASM", "include", "qreg"):
        continue
    g, args = m.groups()
    qs = [int(x) for x in re.findall(r"\[(\d+)\]", args)]
    t = max(depth.get(q, 0) for q in qs) + (1 if g in ONE_ROUND else 0)
    for q in qs:
        depth[q] = t
print(max(depth.values()))
