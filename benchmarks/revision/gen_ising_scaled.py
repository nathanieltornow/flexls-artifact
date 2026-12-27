"""Scale the suite's 1D Ising Trotter circuit to more qubits and steps.

The source circuit (ftcb_ising_1d_5t_n100_s0) is a periodic chain. Each step
applies, for every neighbouring pair (i, i+1), CX - Rz word on i+1 - CX, and
then an X-rotation word on i once both of its ZZ terms are done. This script
keeps that event order, reuses the source's gridsynth rotation words
cyclically (42/43 T each), and writes an N-qubit, S-step circuit, so gate mix
and per-rotation T-count match the benchmark exactly.

    python gen_ising_scaled.py <source.qasm> <N> <S> <out.qasm>
"""
import re
import sys


def words(path):
    """Rotation words of the source, split into ZZ words and X words, each a
    list of single-qubit gate names in order."""
    zz, xx, cur, kind = [], [], None, None
    pending = None
    for line in open(path).read().splitlines()[3:]:
        g, args = re.match(r"(\w+) (.*);", line).groups()
        qs = [int(x) for x in re.findall(r"\[(\d+)\]", args)]
        if g == "cx":
            if cur:
                (zz if kind == "zz" else xx).append(cur)
                cur = None
            # the run directly between the two CXs of a pair is a ZZ word
            pending = "zz" if pending != "zz" else None
            continue
        if cur is None:
            cur, kind = [], ("zz" if pending == "zz" else "x")
        cur.append(g)
    if cur:
        (zz if kind == "zz" else xx).append(cur)
    return zz, xx


def main():
    src, n, steps, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    zz, xx = words(src)
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];"]
    kz = kx = 0

    def run(q, pool, k):
        lines.extend(f"{g} q[{q}];" for g in pool[k % len(pool)])

    for _ in range(steps):
        for i in range(n - 1):
            lines.append(f"cx q[{i}],q[{i + 1}];")
            run(i + 1, zz, kz); kz += 1
            lines.append(f"cx q[{i}],q[{i + 1}];")
            if i >= 1:
                run(i, xx, kx); kx += 1
        lines.append(f"cx q[0],q[{n - 1}];")
        run(n - 1, zz, kz); kz += 1
        lines.append(f"cx q[0],q[{n - 1}];")
        run(n - 1, xx, kx); kx += 1
        run(0, xx, kx); kx += 1
    open(out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
