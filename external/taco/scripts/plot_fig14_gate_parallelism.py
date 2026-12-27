#!/usr/bin/env python3
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    series = defaultdict(list)
    with Path(args.input).open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            series[row["circuit"]].append(int(row["gate_count"]))

    pbc_data = series["pbc"]
    original_data = series["original"]
    taco_data = series["taco"]

    plt.rcParams.update({"font.size": 8, "figure.dpi": 200, "font.family": "sans-serif", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.375, 2.2))

    boxprops = dict(linestyle='-', linewidth=1, color='black', facecolor='#133E87')
    medianprops = dict(linestyle='-', linewidth=1.5, color='red')
    whiskerprops = dict(linestyle='-', linewidth=1.5, color='black')

    ax.boxplot([pbc_data, original_data, taco_data],
               showfliers=False,
               patch_artist=True,
               boxprops=boxprops,
               medianprops=medianprops,
               whiskerprops=whiskerprops,
               widths=0.5,
               whis=[0, 100])

    ax.set_ylim(0, 20)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)
    ax.set_xticklabels(['PBC', 'Clifford+T', 'TACO'])
    fig.text(0, 0.5, 'Gate parallelism\n(Higher is better)', ha='center', va='center', rotation='vertical', fontsize=8)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=1000, bbox_inches='tight', pad_inches=0.02)
    print(f"Wrote: {out}")


if __name__ == "__main__":
    main()
