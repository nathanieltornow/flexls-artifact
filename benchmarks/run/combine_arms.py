"""Concatenate per-arm CSVs of one system into its single data file.

Every system in benchmarks/data/ is one CSV. Where a system was swept under
several configurations (a decomposition basis, an ablation switch, a
scheduling window), each sweep is one arm: its rows carry the arm's name in a
trailing ``arm`` column and are otherwise unchanged, in the order the sweeps
are listed. Consumers select an arm by that column instead of by file name.

Usage:
    python -m benchmarks.run.combine_arms --out data/rushhour.csv \
        base=sweep.csv cxt=sweep_cxt.csv static=sweep_static.csv

Every input must share the same header.
"""
import argparse
import csv
import sys


def combine(pairs, out):
    header = None
    with open(out, "w", newline="") as f:
        writer = None
        for arm, path in pairs:
            with open(path, newline="") as g:
                reader = csv.reader(g)
                head = next(reader)
                if header is None:
                    header = head
                    writer = csv.writer(f, lineterminator="\n")
                    writer.writerow(header + ["arm"])
                elif head != header:
                    sys.exit(f"{path}: header differs from {pairs[0][1]}")
                for row in reader:
                    writer.writerow(row + [arm])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("arms", nargs="+", metavar="ARM=CSV")
    args = ap.parse_args()
    pairs = []
    for spec in args.arms:
        arm, _, path = spec.partition("=")
        if not path:
            ap.error(f"expected ARM=CSV, got {spec!r}")
        pairs.append((arm, path))
    combine(pairs, args.out)
    print(f"wrote {args.out}: {len(pairs)} arm(s)")


if __name__ == "__main__":
    main()
