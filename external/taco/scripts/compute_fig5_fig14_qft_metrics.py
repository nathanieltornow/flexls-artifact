#!/usr/bin/env python3
import argparse
import csv
import re
from collections import Counter
from pathlib import Path

QREG_RE = re.compile(r"^qreg\s+([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\];$")
GATE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?\s+(.+);$")


def parse_qasm_ops(path: Path):
    reg_sizes = {}
    ops = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("OPENQASM") or line.startswith("include"):
            continue
        m = QREG_RE.match(line)
        if m:
            reg_sizes[m.group(1)] = int(m.group(2))
            continue
        if line.startswith("creg ") or line.startswith("measure ") or line.startswith("barrier "):
            continue

        gm = GATE_RE.match(line)
        if not gm:
            continue
        arg_text = gm.group(1)
        terms = [x.strip() for x in arg_text.split(",") if x.strip()]
        qubits = []
        for term in terms:
            tm = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]$", term)
            if tm:
                reg = tm.group(1)
                idx = int(tm.group(2))
                if reg in reg_sizes:
                    qubits.append((reg, idx))
                continue
            pm = re.match(r"^[+-]([IXYZ]+)$", term)
            if pm and "q" in reg_sizes:
                pauli = pm.group(1)
                n = reg_sizes["q"]
                if len(pauli) == n:
                    for i, p in enumerate(pauli):
                        if p != "I":
                            qubits.append(("q", i))
        if qubits:
            ops.append(sorted(set(qubits)))
    return ops


def layer_gate_counts_asap(ops):
    # True ASAP layering in program order.
    # For each op, its layer index is 1 + max(last layer of any touched qubit).
    qubit_last_layer = {}
    layer_counts = []
    for op in ops:
        prev = max((qubit_last_layer.get(q, -1) for q in op), default=-1)
        layer = prev + 1
        if layer == len(layer_counts):
            layer_counts.append(0)
        layer_counts[layer] += 1
        for q in op:
            qubit_last_layer[q] = layer
    return layer_counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", required=True)
    ap.add_argument("--pbc", required=True)
    ap.add_argument("--taco", required=True)
    ap.add_argument("--out-opweights", required=True)
    ap.add_argument("--out-parallelism", required=True)
    args = ap.parse_args()

    variants = {
        "original": Path(args.original),
        "pbc": Path(args.pbc),
        "taco": Path(args.taco),
    }

    parsed = {}
    for name, p in variants.items():
        if not p.exists():
            raise SystemExit(f"Missing QASM: {p}")
        parsed[name] = parse_qasm_ops(p)

    op_out = Path(args.out_opweights)
    op_out.parent.mkdir(parents=True, exist_ok=True)
    with op_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["circuit", "weight", "count", "proportion"])
        for name in ["pbc", "taco"]:
            ops = parsed[name]
            total = len(ops)
            ctr = Counter(len(op) for op in ops)
            for weight in sorted(ctr):
                count = ctr[weight]
                prop = (count / total) if total else 0.0
                w.writerow([name, weight, count, f"{prop:.12g}"])

    par_out = Path(args.out_parallelism)
    par_out.parent.mkdir(parents=True, exist_ok=True)
    with par_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["circuit", "layer", "gate_count"])
        for name in ["original", "pbc", "taco"]:
            counts = layer_gate_counts_asap(parsed[name])
            for i, c in enumerate(counts):
                w.writerow([name, i, c])

    print(f"Wrote: {op_out}")
    print(f"Wrote: {par_out}")


if __name__ == "__main__":
    main()
