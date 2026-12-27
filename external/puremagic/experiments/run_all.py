"""Run the full experiment suite and regenerate every figure.

By default this runs on the representative circuit subset (fast).  Pass ``--full``
to run all 29 benchmarks (slow; intended for a many-core machine).  Results are
cached under ``results/``; delete that directory to force a fresh run.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

SCRIPTS = [
    "fig_cultivation.py",
    "fig_efficiency.py",
    "fig_weight_limit.py",
    "fig_flasq.py",
    "fig_tfailures.py",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--no-latex", action="store_true")
    args = ap.parse_args()

    print("== Table I ==")
    table_cmd = [sys.executable, str(HERE / "table1.py")]
    if not args.full:
        from common import DEFAULT_CIRCUITS

        table_cmd += ["--circuits", *DEFAULT_CIRCUITS]
    subprocess.run(table_cmd, check=True)

    for script in SCRIPTS:
        print(f"== {script} ==")
        cmd = [sys.executable, str(HERE / script)]
        if args.full and "weight_limit" not in script:
            cmd.append("--full")
        if args.no_latex:
            cmd.append("--no-latex")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
