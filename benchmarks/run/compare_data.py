"""Compare a regenerated benchmarks/data/ against the shipped one.

Two data directories agree when, file by file, they hold the same rows for
the same circuits once the columns that record wall-clock time are set
aside: those measure the machine, the rest measure the schedules. Rows are
compared as multisets, so order does not matter, and only circuits present
in the regenerated file are compared, so a partial regeneration (one
circuit, a smoke manifest) is checked against just its own rows.

Usage:
    python -m benchmarks.run.compare_data <regenerated-dir> [--shipped DIR]

Exit status is non-zero when any file differs.
"""
import argparse
import csv
import os
import sys
from collections import Counter

# The files a `make data-<system>` target writes. Experiment outputs that
# other scripts keep in the same directory are not part of regeneration.
# DASCOT's simulated-annealing router does not reproduce run to run even
# with its RNGs seeded, so its file is reported but does not fail the check.
PRODUCED = [
    "rushhour.csv", "invariants.csv", "litinski.csv", "lsqca.csv", "o3ls.csv",
    "taco.csv", "taco_legacy.csv", "liblsqecc.csv", "dascot.csv",
    "puremagic.csv", "rushhour_no_pbc.csv",
]
RANDOMIZED = {"dascot.csv"}


# Wall-clock measurements of the run itself. (t_success_s is a result: the
# priced expected time to a successful shot.)
TIMING = {"wall_s", "wall_clock_s", "compile_s", "transpile_s"}


def is_timing(column):
    return column in TIMING


def circuit_of(row):
    return row.get("circuit") or row.get("name")


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def compare(shipped_path, regen_path):
    shipped, regen = load(shipped_path), load(regen_path)
    if not regen:
        return "no rows", 0, 0, 0
    circuits = {circuit_of(r) for r in regen}
    shipped = [r for r in shipped if circuit_of(r) in circuits]
    columns = [c for c in regen[0] if c in shipped[0] and not is_timing(c)] if shipped else []
    missing = [c for c in regen[0] if c not in shipped[0]] if shipped else list(regen[0])
    key = lambda r: tuple(r[c] for c in columns)
    a, b = Counter(map(key, shipped)), Counter(map(key, regen))
    identical = sum((a & b).values())
    status = "same" if a == b and not missing else "DIFFERS"
    if missing:
        status += f" (columns not in shipped: {', '.join(missing)})"
    return status, len(shipped), len(regen), identical


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("regenerated")
    ap.add_argument("--shipped", default=os.path.join(os.path.dirname(__file__), "..", "data"))
    args = ap.parse_args()
    failed = 0
    print(f"{'file':<22} {'shipped':>8} {'regen':>8} {'identical':>10}  status")
    for name in PRODUCED:
        regen_path = os.path.join(args.regenerated, name)
        if not os.path.exists(regen_path):
            print(f"{name:<22} {'-':>8} {'-':>8} {'-':>10}  MISSING")
            failed += 1
            continue
        status, n_ship, n_regen, same = compare(os.path.join(args.shipped, name), regen_path)
        if status != "same" and name in RANDOMIZED:
            status = "differs: randomized router, not reproducible run to run"
        else:
            failed += status != "same"
        print(f"{name:<22} {n_ship:>8} {n_regen:>8} {same:>10}  {status}")
    print(f"\n{'every deterministic file matches the shipped data' if not failed else f'{failed} file(s) differ or are missing'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
