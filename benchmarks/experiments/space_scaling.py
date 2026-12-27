"""Plot logical and feasible-physical space scaling for TACO and Litinski."""

from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "benchmarks/data"
PLOT = ROOT / "benchmarks/plot"
sys.path.insert(0, str(PLOT))

import plot_paper_pareto as pricing  # noqa: E402
from paper_plotting import direction_indicator, figsize, save, setup  # noqa: E402

setup(latex=False)

THEME = {
    "TACO": {"color": "#009988", "marker": "<", "linestyle": "-"},
    "Litinski": {"color": "#228833", "marker": "D", "linestyle": "-."},
}


def family(circuit: str) -> str:
    match = re.match(r"(.+)_n\d+$", circuit)
    return match.group(1) if match else circuit


def main() -> None:
    matched_path = DATA / "taco.csv"
    if not matched_path.exists():
        raise FileNotFoundError(f"matched TACO data not found: {matched_path}")
    invariants, _rushhour = pricing.load()
    taco = pricing.load_taco()

    litinski_tiles = {}
    with (DATA / "litinski.csv").open() as f:
        for row in csv.DictReader(f):
            circuit = row["circuit"]
            tiles = float(row["tiles"])
            litinski_tiles[circuit] = min(tiles, litinski_tiles.get(circuit, tiles))

    rows = []
    for circuit, (q, *_rest) in invariants.items():
        floor = pricing.floor_front(invariants[circuit], False)
        taco_front = pricing.taco_front(circuit, taco)
        litinski_front = pricing.litinski_front(circuit)
        if not floor or not taco_front or not litinski_front:
            continue
        taco_tiles = min(
            1.5 * value[3] + 4 * key[1] + value[5]
            for key, value in taco[circuit].items())
        values = {
            "TACO": (taco_tiles / q, taco_front[0][0] / floor[0][0]),
            "Litinski": (litinski_tiles[circuit] / q,
                         litinski_front[0][0] / floor[0][0]),
        }
        for system, (logical, physical) in values.items():
            rows.append({
                "circuit": circuit,
                "family": family(circuit),
                "qubits": q,
                "system": system,
                "tiles_per_qubit": logical,
                "physical_overhead": physical,
            })

    output = DATA / "space_scaling.csv"
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=figsize("double-column"))
    metrics = (
        ("tiles_per_qubit", "Logical tiles / circuit qubit", "(a) logical layout"),
        ("physical_overhead", "Minimum physical qubits / FLASQ minimum",
         "(b) feasible physical chip"),
    )
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["system"]][row["family"]].append(row)

    for ax, (metric, ylabel, panel) in zip(axes, metrics):
        for system in THEME:
            style = THEME[system]
            for points in grouped[system].values():
                points.sort(key=lambda row: row["qubits"])
                if len(points) > 1:
                    ax.plot([row["qubits"] for row in points],
                            [row[metric] for row in points],
                            color=style["color"], alpha=0.22, linewidth=0.7,
                            linestyle=style["linestyle"])
            points = [row for row in rows if row["system"] == system]
            ax.scatter([row["qubits"] for row in points],
                       [row[metric] for row in points],
                       color=style["color"], marker=style["marker"], s=18,
                       label=system, edgecolors="none", zorder=3)
        ax.set_xscale("log")
        ax.set_xlabel("Circuit qubits")
        ax.set_ylabel(ylabel)
        ax.set_title(panel, fontsize=7, loc="left")
        direction_indicator(ax, "down", "less space")
        indicator = ax.texts[-1]
        indicator.set(position=(0.02, 0.98), rotation=0,
                      horizontalalignment="left")
    axes[0].set_ylim(1.5, 1.95)
    axes[1].set_ylim(1.2, 3.2)
    axes[0].legend(frameon=False, loc="upper right")
    save(fig, "space-scaling")

    for system in THEME:
        subset = [row for row in rows if row["system"] == system]
        print(system,
              f"logical median={np.median([r['tiles_per_qubit'] for r in subset]):.3f}",
              f"physical median={np.median([r['physical_overhead'] for r in subset]):.3f}")


if __name__ == "__main__":
    main()
