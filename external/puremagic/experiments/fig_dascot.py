"""Figure 10: PureMagic versus DASCOT (wisq) spacetime-volume efficiency.

Reads wisq mapping/routing results (produced by ``run_wisq.py``) and compares
spacetime volumes on identical Clifford+T circuits.

(a) Magic states assumed immediately available: PureMagic runs with cultivation
    time set to one and wisq's area is the bare device area.  This isolates
    routing quality.
(b) Realistic magic preparation: PureMagic uses normal cultivation while wisq's
    area is augmented by 121 distillation patches per magic port.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from paper_plotting import direction_indicator, figsize, gmean, save, setup
from common import cached_run
from puremagic.dascot import DISTILLATION_PATCHES_PER_PORT

WISQ_DIR = Path(__file__).resolve().parents[1] / "results" / "wisq"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-latex", action="store_true")
    args = ap.parse_args()
    setup(latex=not args.no_latex)

    rows = []
    for jf in sorted(WISQ_DIR.glob("*.json")):
        d = json.loads(jf.read_text())
        if d.get("status") != "ok":
            continue
        name = d["circuit"]
        area = d["height"] * d["width"]
        steps = d["time_steps"]
        wisq_a = steps * area
        wisq_b = steps * (area + DISTILLATION_PATCHES_PER_PORT * d["n_magic"])
        pm_a = cached_run("dascot", name=name, omega=1, mode="puremagic",
                          magic_always_ready=True).volume_median
        pm_b = cached_run("dascot", name=name, omega=1, mode="puremagic").volume_median
        rows.append((name, wisq_a / pm_a - 1, wisq_b / pm_b - 1))

    if not rows:
        print("no completed wisq results yet")
        return
    rows.sort(key=lambda r: r[0])
    names = [r[0].replace("_", " ") for r in rows]
    x = np.arange(len(rows))

    fig, (axa, axb) = plt.subplots(1, 2, figsize=figsize("double-column"))
    axa.bar(x, [r[1] for r in rows], color="#EE6677")
    axa.axhline(0, color="gray", linewidth=0.6)
    axa.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    axa.set_ylabel("PureMagic efficiency gain over wisq")
    axa.set_title("(a) Magic immediately available", fontsize="small")
    axa.set_xticks(x)
    axa.set_xticklabels(names, rotation=45, ha="right")

    axb.bar(x, [r[2] for r in rows], color="#EE6677")
    axb.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    axb.set_title("(b) With magic preparation", fontsize="small")
    axb.set_xticks(x)
    axb.set_xticklabels(names, rotation=45, ha="right")
    direction_indicator(axb, "up", "better")
    save(fig, "fig10-dascot-comparison")

    print("(a) routing-only gains:", [f"{r[0]}:{100*r[1]:.0f}%" for r in rows])
    print("(b) with-prep gains:", [f"{r[0]}:{100*r[2]:.0f}%" for r in rows])


if __name__ == "__main__":
    main()
