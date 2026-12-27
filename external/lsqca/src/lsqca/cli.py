"""Command-line interface for the LSQCA simulator."""

from __future__ import annotations

import argparse
import sys

from .compiler.lower import compile_circuit
from .evaluate import evaluate_benchmark, load_benchmark


def _cmd_eval(args: argparse.Namespace) -> int:
    print(f"{'design':>12}  {'density':>8}  {'CPI':>8}  {'overhead':>9}  {'#instr':>9}")
    for design in args.designs:
        ev = evaluate_benchmark(
            args.benchmark,
            design=design,
            n_factories=args.factories,
            n_banks=args.banks,
            locality_aware=not args.no_locality,
            period=args.period,
        )
        print(
            f"{design:>12}  {ev.memory_density:>8.3f}  {ev.cpi:>8.3f}  "
            f"{ev.overhead*100:>8.1f}%  {ev.n_instructions:>9}"
        )
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    circuit = load_benchmark(args.benchmark)
    program = compile_circuit(circuit)
    out = sys.stdout if args.output == "-" else open(args.output, "w", encoding="utf-8")
    try:
        out.write(program.to_text())
    finally:
        if out is not sys.stdout:
            out.close()
    print(
        f"# {args.benchmark}: {circuit.n_qubits} qubits, "
        f"{len(circuit.gates)} gates -> {len(program)} LSQCA instructions, "
        f"{program.n_data_cells} data cells",
        file=sys.stderr,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lsqca", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    pe = sub.add_parser("eval", help="evaluate density/CPI/overhead for a benchmark")
    pe.add_argument("benchmark", help="benchmark stem (e.g. adder_n433) or select_w11")
    pe.add_argument("--designs", nargs="+", default=["point", "line", "conventional"])
    pe.add_argument("--factories", type=int, default=1)
    pe.add_argument("--banks", type=int, default=1)
    pe.add_argument("--period", type=int, default=15,
                    help="code beats per magic state per factory (distillation time)")
    pe.add_argument("--no-locality", action="store_true")
    pe.set_defaults(func=_cmd_eval)

    pc = sub.add_parser("compile", help="compile a benchmark to LSQCA instructions")
    pc.add_argument("benchmark")
    pc.add_argument("-o", "--output", default="-")
    pc.set_defaults(func=_cmd_compile)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
